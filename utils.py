import os
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

def loadrgb(path):
    return Image.open(path).convert("RGB")


def load_mask(path):
    return Image.open(path).convert("L")


def scale(image, max_side, is_mask=False):
    if max_side is None or max_side <= 0:
        return image

    width, height = image.size
    long_side = max(width, height)

    if long_side <= max_side:
        return image

    scale = max_side / float(long_side)
    new_width = max(int(round(width * scale)), 1)
    new_height = max(int(round(height * scale)), 1)

    resample = Image.NEAREST if is_mask else Image.BICUBIC
    return image.resize((new_width, new_height), resample=resample)


def pil_mask_to_tensor(mask, device):
    array = np.asarray(mask)
    binary = (array > 0).astype(np.float32)
    return torch.from_numpy(binary).to(device)


def nan_to_num_tensor(x):
    return torch.nan_to_num(
        x.float(),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )


def normalize_vector(x, eps=1e-6):
    x = nan_to_num_tensor(x)
    return x / x.norm(dim=-1, keepdim=True).clamp_min(eps)


def normalize_feature_channel(x, eps=1e-6):
    x = nan_to_num_tensor(x)
    return x / x.norm(dim=0, keepdim=True).clamp_min(eps)


def normalize_map(x, eps=1e-6):
    x = nan_to_num_tensor(x)
    minimum = x.min()
    maximum = x.max()
    return ((x - minimum) / (maximum - minimum).clamp_min(eps)).clamp(0.0, 1.0)


def loadtexts(class_text_path, num_classes):
    mapping = {}

    if not class_text_path:
        return {i: f"class {i}" for i in range(1, num_classes + 1)}

    if not os.path.exists(class_text_path):
        raise FileNotFoundError(class_text_path)

    with open(class_text_path, "r", encoding="utf-8") as file:
        lines = [line.strip() for line in file if line.strip()]

    for index, line in enumerate(lines, start=1):
        parts = line.split()
        if len(parts) >= 2 and parts[0].isdigit():
            class_id = int(parts[0])
            text = " ".join(parts[1:])
        else:
            class_id = index
            text = line
        mapping[class_id] = text

    for class_id in range(1, num_classes + 1):
        mapping.setdefault(class_id, f"class {class_id}")

    return mapping


def make_default_palette(num_classes):
    base_colors = [
        (0, 0, 0),
        (255, 255, 255),
        (0, 0, 255),
        (0, 255, 255),
        (0, 255, 0),
        (255, 204, 0),
    ]
    palette = {0: (0, 0, 0), 255: (255, 255, 255)}

    for class_id in range(1, num_classes + 1):
        palette[class_id] = base_colors[class_id % len(base_colors)]

    return palette


def colorize(label, num_classes):
    palette = make_default_palette(num_classes)
    height, width = label.shape
    color = np.zeros((height, width, 3), dtype=np.uint8)

    for value, rgb in palette.items():
        color[label == value] = rgb

    return Image.fromarray(color)


class SegMetric:
    def __init__(self, num_classes, ignore_label=255):
        self.num_classes = num_classes
        self.ignore_label = ignore_label
        self.intersection = np.zeros(num_classes + 1, dtype=np.float64)
        self.union = np.zeros(num_classes + 1, dtype=np.float64)
        self.target = np.zeros(num_classes + 1, dtype=np.float64)
        self.correct = 0.0
        self.labeled = 0.0

    def update(self, pred_label, gt_label):
        if pred_label.shape != gt_label.shape:
            pred_image = Image.fromarray(pred_label.astype(np.uint8))
            pred_image = pred_image.resize(
                (gt_label.shape[1], gt_label.shape[0]),
                resample=Image.NEAREST,
            )
            pred_label = np.asarray(pred_image).astype(np.int64)

        pred = pred_label.astype(np.int64)
        gt = gt_label.astype(np.int64)

        valid = (gt != self.ignore_label) & (gt != 0)

        self.correct += float(((pred == gt) & valid).sum())
        self.labeled += float(valid.sum())

        for class_id in range(1, self.num_classes + 1):
            pred_class = (pred == class_id) & valid
            gt_class = (gt == class_id) & valid

            self.intersection[class_id] += float((pred_class & gt_class).sum())
            self.union[class_id] += float((pred_class | gt_class).sum())
            self.target[class_id] += float(gt_class.sum())

    def get_scores(self):
        eps = 1e-12
        iou = np.full(self.num_classes + 1, np.nan, dtype=np.float64)
        accuracy = np.full(self.num_classes + 1, np.nan, dtype=np.float64)

        for class_id in range(1, self.num_classes + 1):
            if self.union[class_id] > 0:
                iou[class_id] = self.intersection[class_id] / max(
                    self.union[class_id], eps
                )

            if self.target[class_id] > 0:
                accuracy[class_id] = self.intersection[class_id] / max(
                    self.target[class_id], eps
                )

        valid_iou = iou[1:][~np.isnan(iou[1:])]
        valid_accuracy = accuracy[1:][~np.isnan(accuracy[1:])]

        return {
            "Final_mIoU": float(np.mean(valid_iou)) if valid_iou.size else 0.0,
            "Final_mAcc": float(np.mean(valid_accuracy)) if valid_accuracy.size else 0.0,
            "Final_pAcc": float(self.correct / max(self.labeled, eps)),
            "Final_IoU_per_class": iou[1:],
            "Final_Acc_per_class": accuracy[1:],
        }

def hidden_to_dense_feature(hidden, target_hw, device):
    if hidden is None:
        raise RuntimeError(
            "vision_hidden_states is None. "
            "Check that output_hidden_states=True is supported."
        )

    hidden = hidden.detach().to(device)

    if hidden.ndim == 4:
        if hidden.shape[-1] > hidden.shape[1]:
            feature = hidden[0].permute(2, 0, 1).contiguous()
        else:
            feature = hidden[0].contiguous()

    elif hidden.ndim == 3:
        tokens = hidden[0]
        token_count, channels = tokens.shape

        root = int(round(token_count ** 0.5))
        if root * root == token_count:
            patch_tokens = tokens
            grid_h = grid_w = root
        else:
            root = int(round((token_count - 1) ** 0.5))
            if root * root != token_count - 1:
                raise RuntimeError(
                    "Cannot reshape SAM3 vision tokens to a square map: "
                    f"token_count={token_count}, hidden_shape={tuple(hidden.shape)}"
                )
            patch_tokens = tokens[1:]
            grid_h = grid_w = root

        feature = patch_tokens.reshape(
            grid_h, grid_w, channels
        ).permute(2, 0, 1).contiguous()

    else:
        raise RuntimeError(f"Unsupported hidden shape: {tuple(hidden.shape)}")

    feature = F.interpolate(
        feature[None].float(),
        size=target_hw,
        mode="bilinear",
        align_corners=False,
    )[0]

    return normalize_feature_channel(feature)

def masked_average_pool(
    feature,
    mask,
    eps=1e-6,
):
    mask = mask.float()
    if mask.shape[-2:] != feature.shape[-2:]:
        mask = F.interpolate(
            mask[None, None],
            size=feature.shape[-2:],
            mode="nearest",
        )[0, 0]

    area = mask.sum().clamp_min(eps)
    prototype = (feature * mask[None]).sum(dim=(1, 2)) / area
    return normalize_vector(prototype[None])[0]


@torch.no_grad()
def build_prototypes(
    sam3,
    support_image_paths,
    support_mask_paths,
    text_prompt,
    max_side=512,
    feature_layer=-1,
):
    if len(support_image_paths) != len(support_mask_paths):
        raise ValueError("support image and mask counts must match")

    foreground_prototypes = []
    background_prototypes = []

    for image_path, mask_path in zip(
        support_image_paths,
        support_mask_paths,
    ):
        image = scale(
            loadrgb(image_path),
            max_side=max_side,
            is_mask=False,
        )
        mask_image = scale(
            load_mask(mask_path),
            max_side=max_side,
            is_mask=True,
        )

        if image.size != mask_image.size:
            mask_image = mask_image.resize(
                image.size,
                resample=Image.NEAREST,
            )

        support_mask = pil_mask_to_tensor(mask_image, sam3.device)
        if int(support_mask.sum().item()) < 10:
            print(f"[WARN] Support mask too small, skipped: {mask_path}")
            continue

        feature = sam3.extract_dense_feature(
            image=image,
            text_prompt_for_forward=text_prompt,
            feature_layer=feature_layer,
        )

        foreground_prototypes.append(
            masked_average_pool(feature, support_mask)
        )

        background_mask = 1.0 - support_mask
        if int(background_mask.sum().item()) >= 10:
            background_prototypes.append(
                masked_average_pool(feature, background_mask)
            )

    if not foreground_prototypes:
        raise RuntimeError("No valid foreground support prototype was built.")

    foreground = normalize_vector(
        torch.stack(foreground_prototypes, dim=0).mean(dim=0)[None]
    )[0]

    if background_prototypes:
        background = normalize_vector(
            torch.stack(background_prototypes, dim=0).mean(dim=0)[None]
        )[0]
    else:
        background = torch.zeros_like(foreground)

    return foreground, background


def masked_scalar_mean(
    x,
    mask,
    eps=1e-6,
):
    mask = mask.float()
    if x.shape[-2:] != mask.shape[-2:]:
        x = F.interpolate(
            x[None, None],
            size=mask.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )[0, 0]
    return (x * mask).sum() / mask.sum().clamp_min(eps)


def dilate_mask(mask, kernel_size= 31):
    if kernel_size <= 1:
        return mask.bool()

    if kernel_size % 2 == 0:
        kernel_size += 1

    padding = kernel_size // 2
    return F.max_pool2d(
        mask.float()[None, None],
        kernel_size=kernel_size,
        stride=1,
        padding=padding,
    )[0, 0] > 0.5


def make_context_mask(
    mask,
    kernel_size=31,
):
    mask = mask.bool()
    ring = dilate_mask(mask, kernel_size) & (~mask)
    if int(ring.sum().item()) > 5:
        return ring
    return ~mask


@torch.no_grad()
def score_units(
    mask_units,
    mask_unit_scores,
    similarity,
    foreground_weight,
    background_weight,
    text_weight,
    semantic_weight,
    sam_weight,
    context_weight,
    sim_raw_weight,
):
    device = mask_units.device
    unit_count, height, width = mask_units.shape
    total_area = float(height * width)

    raw_weight = min(max(float(sim_raw_weight), 0.0), 1.0)
    advected_weight = 1.0 - raw_weight

    foreground_map = (
        raw_weight * similarity["foreground_raw"]
        + advected_weight * similarity["foreground_advected"]
    )
    background_map = (
        raw_weight * similarity["background_raw"]
        + advected_weight * similarity["background_advected"]
    )
    text_map = (
        raw_weight * similarity["text_raw"]
        + advected_weight * similarity["text_advected"]
    )
    semantic_map = similarity["potential"]

    scores = torch.full(
        (unit_count,),
        -1e4,
        dtype=torch.float32,
        device=device,
    )

    for unit_index in range(unit_count):
        unit = mask_units[unit_index].bool()
        unit_float = unit.float()
        area_ratio = float(unit_float.sum().item()) / total_area

        if area_ratio < 0.00005 or area_ratio > 0.90:
            continue

        foreground_similarity = masked_scalar_mean(
            foreground_map,
            unit_float,
        )
        background_similarity = masked_scalar_mean(
            background_map,
            unit_float,
        )
        text_similarity = masked_scalar_mean(
            text_map,
            unit_float,
        )
        semantic_score = masked_scalar_mean(
            semantic_map,
            unit_float,
        )

        context = make_context_mask(unit, kernel_size=21)
        if int(context.sum().item()) > 5:
            context_float = context.float()
            context_foreground = masked_scalar_mean(
                foreground_map,
                context_float,
            )
            context_background = masked_scalar_mean(
                background_map,
                context_float,
            )
            context_support = (
                context_background - context_foreground
            )
        else:
            context_support = torch.tensor(
                0.0,
                dtype=torch.float32,
                device=device,
            )

        if unit_index < mask_unit_scores.shape[0]:
            sam_score = mask_unit_scores[unit_index].float().clamp(0.0, 1.0)
        else:
            sam_score = torch.tensor(
                0.0,
                dtype=torch.float32,
                device=device,
            )

        foreground_term = (foreground_similarity + 1.0) / 2.0
        background_term = (background_similarity + 1.0) / 2.0
        text_term = (text_similarity + 1.0) / 2.0
        context_term = (context_support + 1.0) / 2.0

        raw_score = (
            foreground_weight * foreground_term
            - background_weight * background_term
            + text_weight * text_term
            + semantic_weight * semantic_score
            + sam_weight * sam_score
            + context_weight * context_term
        )

        scores[unit_index] = torch.sigmoid(raw_score / 0.5)

    return scores
