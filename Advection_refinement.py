import torch
import torch.nn.functional as F
from utils import normalize_feature_channel, normalize_map, normalize_vector

class AdvectionRefiner:
    def _project_text_to_image_dim(
        self,
        text_embedding,
        target_dim,
    ):
        if text_embedding is None:
            return None

        if text_embedding.numel() != target_dim:
            return None

        return normalize_vector(text_embedding[None])[0]


    def _prepare_sam3_text_map(
        self,
        text_map,
        target_hw,
        device,
    ):
        if text_map is None:
            return None

        text_map = torch.nan_to_num(
            text_map.detach().float().to(device),
            nan=0.0,
            posinf=1.0,
            neginf=0.0,
        )

        while text_map.ndim > 2:
            text_map = text_map[0]

        if text_map.ndim != 2:
            return None

        if text_map.shape[-2:] != target_hw:
            text_map = F.interpolate(
                text_map[None, None],
                size=target_hw,
                mode="bilinear",
                align_corners=False,
            )[0, 0]

        return normalize_map(text_map)


    def _cosine_similarity_map(
        self,
        feature,
        prototype,
    ):
        feature = normalize_feature_channel(feature)
        prototype = normalize_vector(prototype[None])[0].to(feature.device)
        return torch.einsum(
            "chw,c->hw",
            feature,
            prototype,
        ).clamp(-1.0, 1.0)


    def _build_competitive_text_gated_potential(
        self,
        foreground_response,
        background_response,
        text_probability=None,
        text_gate_strength=0.05,
    ):
        foreground_response = torch.nan_to_num(
            foreground_response.float(),
            nan=0.0,
            posinf=1.0,
            neginf=-1.0,
        ).clamp(-1.0, 1.0)

        background_response = torch.nan_to_num(
            background_response.float(),
            nan=0.0,
            posinf=1.0,
            neginf=-1.0,
        ).clamp(-1.0, 1.0)

        logits = torch.stack(
            [foreground_response, background_response],
            dim=0,
        )
        visual_probability = torch.softmax(logits, dim=0)[0]

        alpha = min(max(float(text_gate_strength), 0.0), 1.0)
        if text_probability is None or alpha <= 0.0:
            return visual_probability.clamp(0.0, 1.0)

        text_probability = torch.nan_to_num(
            text_probability.float(),
            nan=0.5,
            posinf=1.0,
            neginf=0.0,
        ).clamp(0.0, 1.0)

        text_gate = (1.0 - alpha) + alpha * text_probability
        potential = visual_probability * text_gate

        return torch.nan_to_num(
            potential,
            nan=0.0,
            posinf=1.0,
            neginf=0.0,
        ).clamp(0.0, 1.0)


    def _build_semantic_potential(
        self,
        query_feature,
        foreground_prototype,
        background_prototype,
        text_embedding,
        text_weight=0.05,
        text_map=None,
    ):

        channels = query_feature.shape[0]
        target_hw = query_feature.shape[-2:]
        device = query_feature.device

        foreground_similarity = self._cosine_similarity_map(
            query_feature,
            foreground_prototype,
        )

        if float(background_prototype.abs().sum().item()) > 0:
            background_similarity = self._cosine_similarity_map(
                query_feature,
                background_prototype,
            )
        else:
            background_similarity = torch.zeros_like(foreground_similarity)

        text_probability = None
        if text_weight > 0:
            aligned_text_map = self._prepare_sam3_text_map(
                text_map,
                target_hw=target_hw,
                device=device,
            )

            if aligned_text_map is not None:
                text_probability = aligned_text_map.clamp(0.0, 1.0)
            else:
                aligned_text = self._project_text_to_image_dim(
                    text_embedding,
                    channels,
                )
                if aligned_text is not None:
                    text_similarity = self._cosine_similarity_map(
                        query_feature,
                        aligned_text,
                    )
                    text_probability = (text_similarity + 1.0) / 2.0

        return self._build_competitive_text_gated_potential(
            foreground_response=foreground_similarity,
            background_response=background_similarity,
            text_probability=text_probability,
            text_gate_strength=text_weight,
        )


    def _spatial_gradient(
        self,
        x,
    ):
        if x.ndim == 2:
            batched = x[None, None]
            mode = "hw"
        elif x.ndim == 3:
            batched = x[None]
            mode = "chw"
        else:
            raise ValueError(f"Unsupported gradient input shape: {tuple(x.shape)}")

        grad_x = torch.zeros_like(batched)
        grad_y = torch.zeros_like(batched)

        if batched.shape[-1] > 1:
            grad_x[..., :, 1:-1] = 0.5 * (
                batched[..., :, 2:] - batched[..., :, :-2]
            )
            grad_x[..., :, 0] = (
                batched[..., :, 1] - batched[..., :, 0]
            )
            grad_x[..., :, -1] = (
                batched[..., :, -1] - batched[..., :, -2]
            )

        if batched.shape[-2] > 1:
            grad_y[..., 1:-1, :] = 0.5 * (
                batched[..., 2:, :] - batched[..., :-2, :]
            )
            grad_y[..., 0, :] = (
                batched[..., 1, :] - batched[..., 0, :]
            )
            grad_y[..., -1, :] = (
                batched[..., -1, :] - batched[..., -2, :]
            )

        if mode == "hw":
            return grad_x[0, 0], grad_y[0, 0]
        return grad_x[0], grad_y[0]


    def _build_normalized_velocity(self, potential, eps=1e-6):
        potential_grad_x, potential_grad_y = self._spatial_gradient(potential)

        magnitude = torch.sqrt(
            potential_grad_x.square()
            + potential_grad_y.square()
            + eps
        )

        denominator = magnitude.clamp_min(eps)

        return (
            -potential_grad_x / denominator,
            -potential_grad_y / denominator,
        )


    @torch.no_grad()
    def refine_features(
        self,
        query_feature,
        foreground_prototype,
        background_prototype,
        text_embedding,
        steps=2,
        dt=0.06,
        strength=0.18,
        text_weight=0.05,
        text_map=None,
        eps=1e-6,
    ):
        potential = self._build_semantic_potential(
            query_feature=query_feature,
            foreground_prototype=foreground_prototype,
            background_prototype=background_prototype,
            text_embedding=text_embedding,
            text_weight=text_weight,
            text_map=text_map,
        )

        if steps <= 0 or dt <= 0 or strength <= 0:
            return query_feature

        feature = query_feature
        velocity_x, velocity_y = self._build_normalized_velocity(
            potential,
            eps=eps,
        )

        strength = min(max(float(strength), 0.0), 1.0)
        dt = float(dt)

        for _ in range(int(steps)):
            current_score = self._build_semantic_potential(
                query_feature=feature,
                foreground_prototype=foreground_prototype,
                background_prototype=background_prototype,
                text_embedding=text_embedding,
                text_weight=text_weight,
                text_map=text_map,
            )
            score_grad_x, score_grad_y = self._spatial_gradient(current_score)
            score_directional = (
                velocity_x * score_grad_x
                + velocity_y * score_grad_y
            )
            score_gate = (score_directional < 0.0).to(feature.dtype)

            grad_x, grad_y = self._spatial_gradient(feature)
            advection = (
                velocity_x[None] * grad_x
                + velocity_y[None] * grad_y
            )
            gated_advection = score_gate[None] * advection
            transported = feature - dt * gated_advection
            feature = (
                (1.0 - strength) * feature
                + strength * transported
            )
        feature = normalize_feature_channel(feature)

        return feature


    @torch.no_grad()
    def refine_similarity_maps(
        self,
        query_feature,
        foreground_prototype,
        background_prototype,
        text_embedding,
        text_map=None,
        steps=2,
        dt=0.06,
        strength=0.18,
        text_weight=0.05,
        eps=1e-6,
    ):
        channels = query_feature.shape[0]
        device = query_feature.device
        query_feature = normalize_feature_channel(query_feature)

        foreground_prototype = normalize_vector(
            foreground_prototype[None]
        )[0].to(device)

        has_background = float(background_prototype.abs().sum().item()) > 0
        if has_background:
            background_prototype = normalize_vector(
                background_prototype[None]
            )[0].to(device)

        foreground_raw = self._cosine_similarity_map(
            query_feature,
            foreground_prototype,
        )
        background_raw = (
            self._cosine_similarity_map(query_feature, background_prototype)
            if has_background
            else torch.zeros_like(foreground_raw)
        )

        aligned_text_map = None
        aligned_text = None
        text_probability = None

        if text_weight > 0:
            aligned_text_map = self._prepare_sam3_text_map(
                text_map,
                target_hw=query_feature.shape[-2:],
                device=device,
            )
            if aligned_text_map is None:
                aligned_text = self._project_text_to_image_dim(
                    text_embedding,
                    channels,
                )

        if aligned_text_map is not None:
            text_probability = aligned_text_map.clamp(0.0, 1.0)
            text_raw = text_probability * 2.0 - 1.0
        elif aligned_text is not None:
            text_raw = self._cosine_similarity_map(query_feature, aligned_text)
            text_probability = (text_raw + 1.0) / 2.0
        else:
            text_raw = torch.zeros_like(foreground_raw)

        potential = self._build_competitive_text_gated_potential(
            foreground_response=foreground_raw,
            background_response=background_raw,
            text_probability=text_probability,
            text_gate_strength=text_weight,
        )

        result = {
            "foreground_raw": foreground_raw,
            "background_raw": background_raw,
            "text_raw": text_raw,
            "foreground_advected": foreground_raw.clone(),
            "background_advected": background_raw.clone(),
            "text_advected": text_raw.clone(),
            "potential": potential,
        }

        if steps <= 0 or dt <= 0 or strength <= 0:
            return result

        velocity_x, velocity_y = self._build_normalized_velocity(
            potential,
            eps=eps,
        )

        strength = min(max(float(strength), 0.0), 1.0)
        dt = float(dt)

        foreground = result["foreground_advected"]
        background = result["background_advected"]
        text_similarity_map = result["text_advected"]

        for _ in range(int(steps)):
            fg_grad_x, fg_grad_y = self._spatial_gradient(foreground)
            fg_directional = (
                velocity_x * fg_grad_x
                + velocity_y * fg_grad_y
            )
            fg_gate = (fg_directional < 0.0).to(foreground.dtype)
            fg_advection = fg_gate * fg_directional
            foreground = foreground - strength * dt * fg_advection

            bg_grad_x, bg_grad_y = self._spatial_gradient(background)
            bg_directional = (
                velocity_x * bg_grad_x
                + velocity_y * bg_grad_y
            )
            bg_gate = (bg_directional > 0.0).to(background.dtype)
            bg_advection = bg_gate * bg_directional
            background = background - strength * dt * bg_advection

            if text_weight > 0 and (aligned_text_map is not None or aligned_text is not None):
                text_grad_x, text_grad_y = self._spatial_gradient(text_similarity_map)
                text_directional = (
                    velocity_x * text_grad_x
                    + velocity_y * text_grad_y
                )
                directional_text_gate = (text_directional < 0.0).to(
                    text_similarity_map.dtype
                )
                text_advection = directional_text_gate * text_directional
                text_similarity_map = (
                    text_similarity_map
                    - strength * dt * text_advection
                )

            foreground = torch.nan_to_num(
                foreground,
                nan=0.0,
                posinf=1.0,
                neginf=-1.0,
            ).clamp(-1.0, 1.0)
            background = torch.nan_to_num(
                background,
                nan=0.0,
                posinf=1.0,
                neginf=-1.0,
            ).clamp(-1.0, 1.0)
            text_similarity_map = torch.nan_to_num(
                text_similarity_map,
                nan=0.0,
                posinf=1.0,
                neginf=-1.0,
            ).clamp(-1.0, 1.0)

        result["foreground_advected"] = foreground
        result["background_advected"] = background
        result["text_advected"] = text_similarity_map
        return result
