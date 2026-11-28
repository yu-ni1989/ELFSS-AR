import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import Sam3Model, Sam3Processor, pipeline
from utils import hidden_to_dense_feature, normalize_map, normalize_vector

class SAM3Wrapper:
    def __init__(
        self,
        model_name,
        device = None,
        dtype = "fp16",
        amg_device = None,
    ):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        self.device = torch.device(device)

        if dtype == "bf16" and self.device.type == "cuda":
            torch_dtype = torch.bfloat16
        elif dtype == "fp16" and self.device.type == "cuda":
            torch_dtype = torch.float16
        else:
            torch_dtype = torch.float32

        print(f"[INFO] Loading SAM3 feature model: {model_name}")
        print(f"[INFO] feature device={self.device}, dtype={torch_dtype}")

        self.processor = Sam3Processor.from_pretrained(model_name)
        self.model = Sam3Model.from_pretrained(
            model_name,
            torch_dtype=torch_dtype,
        )
        self.model.to(self.device)
        self.model.eval()

        if amg_device is None or amg_device == "same":
            amg_device = str(self.device)

        if amg_device == "cpu":
            pipeline_device = -1
        else:
            pipeline_device = 0 if torch.cuda.is_available() else -1

        print(f"[INFO] Loading SAM3 mask-generation pipeline on {amg_device}")


        self.mask_generator = pipeline(
            task="mask-generation",
            model=model_name,
            device=pipeline_device,
        )

    @torch.no_grad()
    def get_text_feature(self, text_prompt) :

        try:
            text_inputs = self.processor(
                text=text_prompt,
                return_tensors="pt",
            ).to(self.device)

            outputs = self.model.get_text_features(**text_inputs)

            if torch.is_tensor(outputs):
                text_embeddings = outputs
            elif hasattr(outputs, "text_embeds"):
                text_embeddings = outputs.text_embeds
            elif hasattr(outputs, "pooler_output"):
                text_embeddings = outputs.pooler_output
            elif hasattr(outputs, "last_hidden_state"):

                text_embeddings = outputs.last_hidden_state.mean(dim=1)
            elif isinstance(outputs, (tuple, list)) and len(outputs) > 0:
                text_embeddings = outputs[0]
            else:
                raise TypeError(
                    f"Unexpected get_text_features return type: {type(outputs)}"
                )

            if text_embeddings.ndim == 3:
                text_embeddings = text_embeddings.mean(dim=1)
            if text_embeddings.ndim == 2:
                text_embeddings = text_embeddings[0]
            if text_embeddings.ndim != 1:
                raise RuntimeError(
                    f"Unexpected text embedding shape: {tuple(text_embeddings.shape)}"
                )

            return normalize_vector(
                text_embeddings.detach().float().to(self.device)[None]
            )[0]

        except Exception as error:
            print(f"[WARN] Failed to extract SAM3 text feature: {error!r}")
            print("[WARN] Continuing without direct text similarity.")
            return None

    def _extract_features(self, image, text_prompt_for_forward, feature_layer):
        inputs = self.processor(
            images=image,
            text=text_prompt_for_forward,
            return_tensors="pt",
        ).to(self.device)

        outputs = self.model(
            **inputs,
            output_hidden_states=True,
            return_dict=True,
        )

        hidden_states = getattr(outputs, "vision_hidden_states", None)
        if hidden_states is None:
            raise RuntimeError(
                "SAM3 output has no vision_hidden_states. "
                "Use a Transformers version that exposes them."
            )

        target_hw = (image.size[1], image.size[0])
        hidden = hidden_states[feature_layer]
        feature = hidden_to_dense_feature(hidden, target_hw, self.device)
        return feature, outputs

    @torch.no_grad()
    def extract_dense_feature(self, image, text_prompt_for_forward, feature_layer=-1):
        feature, _ = self._extract_features(image, text_prompt_for_forward, feature_layer)
        return feature

    @torch.no_grad()
    def extract_dense_feature_and_text_map(self, image, text_prompt_for_forward, feature_layer=-1):
        query_feature, outputs = self._extract_features(image, text_prompt_for_forward, feature_layer)
        target_hw = (image.size[1], image.size[0])

        text_map = None
        semantic = None
        for attr_name in (
            "semantic_seg",
            "pred_semantic_logits",
            "semantic_logits",
            "pred_logits_map",
        ):
            value = getattr(outputs, attr_name, None)
            if value is not None and torch.is_tensor(value):
                semantic = value
                break

        if semantic is not None:
            semantic = semantic.detach().float().to(self.device)


            if semantic.ndim == 4:
                semantic = semantic[0, 0]
            elif semantic.ndim == 3:
                semantic = semantic[0]
            elif semantic.ndim != 2:
                semantic = None

            if semantic is not None:
                semantic = F.interpolate(
                    semantic[None, None],
                    size=target_hw,
                    mode="bilinear",
                    align_corners=False,
                )[0, 0]


                if float(semantic.min().item()) < 0.0 or float(semantic.max().item()) > 1.0:
                    semantic = torch.sigmoid(semantic)

                text_map = normalize_map(semantic)

        return query_feature, text_map

    @torch.no_grad()
    def generate_category_agnostic_masks(
        self,
        image,
        min_area = 20,
        max_masks = 500,
        pred_iou_thresh = 0.25,
        stability_score_thresh = 0.25,
    ) :

        generation_kwargs = {
            "pred_iou_thresh": pred_iou_thresh,
            "stability_score_thresh": stability_score_thresh,
        }

        try:
            raw = self.mask_generator(image, **generation_kwargs)
        except (TypeError, ValueError) as error:
            print(
                "[WARN] Some mask-generation parameters are unsupported by "
                f"this Transformers version: {error}"
            )
            print("[WARN] Falling back to the pipeline defaults.")
            raw = self.mask_generator(image)

        masks_raw = []
        scores_raw = []

        def parse_mask(mask_object, score_object = None) :
            if mask_object is None:
                return

            if isinstance(mask_object, Image.Image):
                array = np.asarray(mask_object.convert("L")) > 0
            elif isinstance(mask_object, np.ndarray):
                array = mask_object
                if array.ndim == 3:
                    array = array[..., 0]
                array = array > 0
            elif torch.is_tensor(mask_object):
                array_tensor = mask_object.detach().cpu()
                while array_tensor.ndim > 2:
                    array_tensor = array_tensor[0]
                array = array_tensor.numpy() > 0
            else:
                return

            mask_tensor = torch.from_numpy(array).to(self.device)

            if int(mask_tensor.sum().item()) < min_area:
                return

            try:
                score = float(score_object) if score_object is not None else 1.0
            except (TypeError, ValueError):
                score = 1.0

            if not np.isfinite(score):
                score = 0.0

            masks_raw.append(mask_tensor)
            scores_raw.append(score)

        if isinstance(raw, dict):
            if "masks" in raw:
                raw_masks = raw.get("masks", [])
                raw_scores = raw.get("scores", None)
                if raw_scores is None:
                    raw_scores = [1.0] * len(raw_masks)
                for mask_object, score_object in zip(raw_masks, raw_scores):
                    parse_mask(mask_object, score_object)
            elif "mask" in raw:
                parse_mask(
                    raw.get("mask"),
                    raw.get("score", raw.get("stability_score", 1.0)),
                )

        elif isinstance(raw, list):
            for item in raw:
                if isinstance(item, dict):
                    if "mask" in item:
                        parse_mask(
                            item.get("mask"),
                            item.get("score", item.get("stability_score", 1.0)),
                        )
                    elif "masks" in item:
                        raw_masks = item.get("masks", [])
                        raw_scores = item.get("scores", [1.0] * len(raw_masks))
                        for mask_object, score_object in zip(
                            raw_masks, raw_scores
                        ):
                            parse_mask(mask_object, score_object)
                else:
                    parse_mask(item, 1.0)

        height, width = image.size[1], image.size[0]

        if not masks_raw:
            print(
                "[WARN] Automatic mask generation returned no valid masks. "
                "Using one full-image fallback unit."
            )
            return (
                torch.ones(
                    (1, height, width),
                    dtype=torch.bool,
                    device=self.device,
                ),
                torch.zeros((1,), dtype=torch.float32, device=self.device),
            )

        masks_stack = torch.stack(masks_raw, dim=0)
        scores_tensor = torch.tensor(
            scores_raw,
            dtype=torch.float32,
            device=self.device,
        )
        del masks_raw, scores_raw, raw


        order = torch.argsort(scores_tensor, descending=True)
        assigned = torch.zeros(
            (height, width),
            dtype=torch.bool,
            device=self.device,
        )

        superpixels = []
        super_scores = []

        for index in order:
            region = masks_stack[int(index.item())] & (~assigned)
            if int(region.sum().item()) < min_area:
                continue

            superpixels.append(region)
            super_scores.append(float(scores_tensor[index].item()))
            assigned |= region


            if len(superpixels) >= max(max_masks - 1, 1):
                break

        leftover = ~assigned
        if int(leftover.sum().item()) > 0:
            superpixels.append(leftover)
            super_scores.append(0.0)

        return (
            torch.stack(superpixels, dim=0),
            torch.tensor(
                super_scores,
                dtype=torch.float32,
                device=self.device,
            ),
        )
