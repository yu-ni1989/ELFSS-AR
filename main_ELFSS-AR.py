import argparse
import os
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm
from Dataset import Dataset
from model import SAM3Wrapper
from Advection_refinement import AdvectionRefiner
from utils import (
    SegMetric,
    build_prototypes,
    colorize,
    score_units,
    loadtexts,
    loadrgb,
    scale,
)

def infer(sample, sam3, class_texts, args, prototype_cache=None, refiner=None):
    refiner = AdvectionRefiner() if refiner is None else refiner
    query_image = scale(loadrgb(sample["query_image_path"]), max_side=args.max_side, is_mask=False)
    width, height = query_image.size
    prototype_cache = {} if prototype_cache is None else prototype_cache

    mask_units, mask_unit_scores = sam3.generate_category_agnostic_masks(
        image=query_image,
        min_area=args.amg_min_area,
        max_masks=args.amg_max_masks,
    )

    class_ids = list(range(1, args.num_classes + 1))


    valid_class_ids = []
    support_images = sample.get("support_image_paths", {})

    for class_id in class_ids:
        if class_id not in prototype_cache:
            if class_id not in support_images:
                raise ValueError(f"Missing support images for class {class_id}")

            text_prompt = class_texts.get(class_id, f"class {class_id}")
            fg_proto, bg_proto = build_prototypes(
                sam3=sam3,
                support_image_paths=support_images[class_id],
                support_mask_paths=sample["support_mask_paths"][class_id],
                text_prompt=text_prompt,
                max_side=args.max_side,
                feature_layer=args.feature_layer,
            )

            prototype_cache[class_id] = {
                "foreground_prototype": fg_proto,
                "background_prototype": bg_proto,
                "text_embedding": sam3.get_text_feature(text_prompt),
                "text_prompt": text_prompt,
            }

        valid_class_ids.append(class_id)

    if not valid_class_ids:
        return np.full((height, width), 0, dtype=np.uint8)

    all_class_scores = torch.full(
        (len(valid_class_ids), mask_units.shape[0]),
        -1e4,
        dtype=torch.float32,
        device=sam3.device,
    )

    for i, class_id in enumerate(valid_class_ids):
        cached = prototype_cache[class_id]
        fg_proto = cached["foreground_prototype"]
        bg_proto = cached["background_prototype"]
        text_embedding = cached.get("text_embedding")

        query_feature, text_map = sam3.extract_dense_feature_and_text_map(
            image=query_image,
            text_prompt_for_forward=cached["text_prompt"],
            feature_layer=args.feature_layer,
        )

        query_feature = refiner.refine_features(
            query_feature=query_feature,
            foreground_prototype=fg_proto,
            background_prototype=bg_proto,
            text_embedding=text_embedding,
            steps=args.adv_steps,
            dt=args.adv_dt,
            strength=args.adv_strength,
            text_weight=args.adv_w_text,
            text_map=text_map,
        )

        similarity = refiner.refine_similarity_maps(
            query_feature=query_feature,
            foreground_prototype=fg_proto,
            background_prototype=bg_proto,
            text_embedding=text_embedding,
            text_map=text_map,
            steps=args.sim_adv_steps,
            dt=args.sim_adv_dt,
            strength=args.sim_adv_strength,
            text_weight=args.sim_adv_w_text,
        )

        class_scores = score_units(
            mask_units=mask_units,
            mask_unit_scores=mask_unit_scores,
            similarity=similarity,
            foreground_weight=args.mask_w_fg,
            background_weight=args.mask_w_bg,
            text_weight=args.mask_w_text,
            semantic_weight=args.mask_w_sem,
            sam_weight=args.mask_w_sam,
            context_weight=args.mask_w_context,
            sim_raw_weight=args.sim_raw_weight,
        )

        all_class_scores[i] = class_scores

    best_scores, best_indices = all_class_scores.max(dim=0)
    label_map = torch.full(
        (height, width), 0, dtype=torch.long, device=sam3.device
    )

    for i in range(mask_units.shape[0]):
        if best_scores[i].item() >= 0.0:
            label_map[mask_units[i]] = valid_class_ids[best_indices[i].item()]

    return label_map.cpu().numpy().astype(np.uint8)

def run(args):
    os.makedirs(args.out_dir, exist_ok=True)
    gray_dir = os.path.join(args.out_dir, "gray_pred")
    color_dir = os.path.join(args.out_dir, "color_pred")

    for directory in (gray_dir, color_dir):
        os.makedirs(directory, exist_ok=True)

    class_texts = loadtexts(args.class_texts, args.num_classes)

    dataset = Dataset(
        root=args.data_root,
        mode=args.mode,
        shot=args.shot,
        num_classes=args.num_classes,
        image_ext=args.image_ext,
        mask_ext=args.mask_ext,
        min_support_pixels=2500,
        max_items=0,
        seed=args.seed,
    )

    sam3 = SAM3Wrapper(
        model_name=args.model_name,
        device=args.device,
        dtype=args.dtype,
        amg_device=args.amg_device,
    )
    refiner = AdvectionRefiner()
    cache = {}
    metric = SegMetric(args.num_classes, args.ignore_label)

    for sample in tqdm(dataset):
        query_id = sample["id_q"]
        prediction = infer(sample, sam3, class_texts, args, cache, refiner=refiner)

        Image.fromarray(prediction).save(os.path.join(gray_dir, f"{query_id}.png"))
        colorize(prediction, args.num_classes).save(
            os.path.join(color_dir, f"{query_id}.png")
        )

        ground_truth = np.asarray(
            Image.open(sample["query_label_path"]), dtype=np.int64
        )
        metric.update(pred_label=prediction, gt_label=ground_truth)

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    scores = metric.get_scores()
    title = "SAM3-CDFSS MaskUnit Pure-Advection Multi-class Results"

    print("\n" + "_" * 80)
    print(title)
    for name in ("Final_mIoU", "Final_mAcc", "Final_pAcc"):
        print(f"{name.replace('Final_', 'Final ')}:", scores[name])

    for i, value in enumerate(scores["Final_IoU_per_class"], 1):
        value = "nan" if np.isnan(value) else f"{value:.4f}"
        print(f"Final IoU Class {i}: {value}")
    print("_" * 80)

    def format_score(value):
        return "nan" if np.isnan(value) else f"{value:.6f}"

    lines = [
        title,
        f"Final mIoU: {scores['Final_mIoU']}",
        f"Final mAcc: {scores['Final_mAcc']}",
        f"Final pAcc: {scores['Final_pAcc']}",
        "",
        "Final_IoU_per_class:",
        *[
            f"Class {i}: {format_score(v)}"
            for i, v in enumerate(scores["Final_IoU_per_class"], 1)
        ],
        "",
        "Final_Acc_per_class:",
        *[
            f"Class {i}: {format_score(v)}"
            for i, v in enumerate(scores["Final_Acc_per_class"], 1)
        ],
    ]

    result_path = os.path.join(args.out_dir, "metrics.txt")
    with open(result_path, "w", encoding="utf-8") as file:
        file.write("\n".join(lines) + "\n")

    print(f"Metrics saved to: {result_path}")

def parse_args() :
    parser = argparse.ArgumentParser()


    parser.add_argument("--data-root", type=str, required=True)
    parser.add_argument("--mode", type=str, default="val")
    parser.add_argument("--shot", type=int, default=5)
    parser.add_argument("--num-classes", type=int, default=5)
    parser.add_argument("--image-ext", type=str, default=".tif")
    parser.add_argument("--mask-ext", type=str, default=".png")
    parser.add_argument("--ignore-label", type=int, default=255)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--class-texts", required=True)

    parser.add_argument("--model-name", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--amg-device", default="same", choices=("same", "cuda", "cpu"))
    parser.add_argument("--dtype", default="fp16", choices=("fp32", "fp16", "bf16"))
    parser.add_argument("--max-side", type=int, default=512)
    parser.add_argument("--feature-layer", type=int, default=-1)

    parser.add_argument("--amg-min-area", type=int, default=10)
    parser.add_argument("--amg-max-masks", type=int, default=500)

    parser.add_argument("--adv-steps", type=int, default=2)
    parser.add_argument("--adv-dt", type=float, default=0.06)
    parser.add_argument("--adv-strength", type=float, default=0.18)
    parser.add_argument("--adv-w-text", type=float, default=0.25)

    parser.add_argument("--sim-adv-steps", type=int, default=2)
    parser.add_argument("--sim-adv-dt", type=float, default=0.06)
    parser.add_argument("--sim-adv-strength", type=float, default=0.18)
    parser.add_argument("--sim-adv-w-text", type=float, default=0.25)
    parser.add_argument("--sim-raw-weight", type=float, default=0.50)

    parser.add_argument("--mask-w-fg", type=float, default=1.25)
    parser.add_argument("--mask-w-bg", type=float, default=1.35)
    parser.add_argument("--mask-w-text", type=float, default=0.03)
    parser.add_argument("--mask-w-sem", type=float, default=0.25)
    parser.add_argument("--mask-w-sam", type=float, default=0.01)
    parser.add_argument("--mask-w-context", type=float, default=0.0)

    parser.add_argument("--out-dir", type=str, default="./outputs")

    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
