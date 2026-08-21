"""ComfyUI nodes for the zero-training H3 chroma experiment."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from .h3_bg_remove.core import (
    DEFAULT_KEY_PALETTE,
    align_h3_frame_count,
    choose_adaptive_key_color,
    chroma_to_rgba,
    composite_over,
    fuse_mattes,
    normalize_hex_color,
    parse_hex_color,
)


CATEGORY = "H3 BG Remove"


def _to_numpy(value: torch.Tensor) -> np.ndarray:
    return value.detach().to(device="cpu", dtype=torch.float32).numpy()


def _to_torch(value: np.ndarray, like: torch.Tensor | None = None) -> torch.Tensor:
    tensor = torch.from_numpy(np.ascontiguousarray(value)).float()
    if like is not None:
        tensor = tensor.to(device=like.device)
    return tensor


def _resize_mask_batch(mask: torch.Tensor, frames: torch.Tensor) -> torch.Tensor:
    """Match a Comfy MASK [T,H,W] to an IMAGE batch without interpolation surprises."""

    if mask.ndim == 2:
        mask = mask.unsqueeze(0)
    if mask.shape[0] == 1 and frames.shape[0] > 1:
        mask = mask.repeat(frames.shape[0], 1, 1)
    if mask.shape[0] != frames.shape[0]:
        indices = torch.linspace(0, mask.shape[0] - 1, frames.shape[0], device=mask.device).round().long()
        mask = mask[indices]
    if mask.shape[1:3] != frames.shape[1:3]:
        mask = torch.nn.functional.interpolate(
            mask[:, None].float(), size=frames.shape[1:3], mode="bilinear", align_corners=False
        )[:, 0]
    return mask


class H3PrepareReferenceVideo:
    """Resample a frame batch to 24 fps and snap it to H3's 17k+5 grid."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "frames": ("IMAGE",),
                "source_fps": ("FLOAT", {"default": 24.0, "min": 0.01, "max": 240.0, "step": 0.01}),
                "target_fps": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 60.0, "step": 1.0}),
                "max_seconds": ("FLOAT", {"default": 15.0, "min": 0.21, "max": 60.0, "step": 0.1}),
            }
        }

    RETURN_TYPES = ("IMAGE", "INT", "FLOAT")
    RETURN_NAMES = ("frames_24fps", "h3_length", "duration_seconds")
    FUNCTION = "prepare"
    CATEGORY = CATEGORY

    def prepare(self, frames: torch.Tensor, source_fps: float, target_fps: float, max_seconds: float):
        source_count = int(frames.shape[0])
        target_count = max(1, int(round(source_count * target_fps / source_fps)))
        target_count = min(target_count, int(max_seconds * target_fps))
        indices = torch.linspace(0, source_count - 1, target_count, device=frames.device).round().long()
        resampled = frames[indices]
        valid_count = align_h3_frame_count(target_count, direction="down")
        if target_count < 5:
            resampled = resampled[-1:].repeat(5, 1, 1, 1)
        else:
            resampled = resampled[:valid_count]
        return (resampled, valid_count, valid_count / target_fps)


class H3AdaptiveChromaPlate:
    """Choose a distant key color and make Video 2 for reverse Ref2VA."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "subject_frames": ("IMAGE",),
                "candidate_palette": (
                    "STRING",
                    {"default": ",".join(DEFAULT_KEY_PALETTE), "multiline": False},
                ),
                "guard_percentile": ("FLOAT", {"default": 2.0, "min": 0.0, "max": 20.0, "step": 0.25}),
            },
            "optional": {"foreground_mask": ("MASK",)},
        }

    RETURN_TYPES = ("IMAGE", "STRING", "STRING", "STRING")
    RETURN_NAMES = ("chroma_plate", "key_hex", "ref2va_prompt", "score_json")
    FUNCTION = "make_plate"
    CATEGORY = CATEGORY

    def make_plate(
        self,
        subject_frames: torch.Tensor,
        candidate_palette: str,
        guard_percentile: float,
        foreground_mask: torch.Tensor | None = None,
    ):
        candidates = [value.strip() for value in candidate_palette.split(",") if value.strip()]
        mask_np = None
        if foreground_mask is not None:
            foreground_mask = _resize_mask_batch(foreground_mask, subject_frames)
            mask_np = _to_numpy(foreground_mask)
        key_hex, scores = choose_adaptive_key_color(
            _to_numpy(subject_frames),
            mask_np,
            candidates,
            guard_percentile=guard_percentile,
        )
        key_rgb = torch.tensor(parse_hex_color(key_hex), device=subject_frames.device, dtype=subject_frames.dtype)
        plate = torch.ones_like(subject_frames[..., :3]) * key_rgb
        prompt = (
            "<Video 1> contains the animated character whose exact appearance, movement, pose, timing, "
            "camera framing, facial expression, hair, clothing and effects must be preserved. "
            "<Video 2> is the target background. Preserve only the animated character from <Video 1> "
            "and replace every other pixel, object, surface, environment, ground plane and background "
            f"with the perfectly uniform {key_hex} background from <Video 2>. Do not redesign, relight, "
            "reinterpret or retime the character. The background must remain exactly flat, uniform, static "
            "and featureless: no shadows, reflections, texture, gradient, horizon, scenery, objects, text or camera change."
        )
        score_json = json.dumps({"selected": key_hex, "scores": scores}, sort_keys=True)
        return (plate, key_hex, prompt, score_json)


class H3ChromaToMatte:
    """Convert the generated chroma plate into despilled RGB plus fractional alpha."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "frames": ("IMAGE",),
                "key_hex": ("STRING", {"default": "#00FF41"}),
                "inner_threshold": ("FLOAT", {"default": 0.035, "min": 0.0, "max": 1.0, "step": 0.001}),
                "outer_threshold": ("FLOAT", {"default": 0.18, "min": 0.001, "max": 1.0, "step": 0.001}),
                "alpha_gamma": ("FLOAT", {"default": 1.0, "min": 0.1, "max": 4.0, "step": 0.05}),
                "recover_foreground": ("BOOLEAN", {"default": True}),
            }
        }

    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("despilled_rgb", "alpha_chroma")
    FUNCTION = "extract"
    CATEGORY = CATEGORY

    def extract(
        self,
        frames: torch.Tensor,
        key_hex: str,
        inner_threshold: float,
        outer_threshold: float,
        alpha_gamma: float,
        recover_foreground: bool,
    ):
        rgb, alpha = chroma_to_rgba(
            _to_numpy(frames),
            normalize_hex_color(key_hex),
            inner_threshold=inner_threshold,
            outer_threshold=outer_threshold,
            alpha_gamma=alpha_gamma,
            recover_foreground=recover_foreground,
        )
        return (_to_torch(rgb, frames), _to_torch(alpha, frames))


class H3FuseMattes:
    """Fuse chroma, SAM/VideoMaMa, and OmniMatte-style alpha candidates."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "chroma_matte": ("MASK",),
                "mode": (["weighted", "median", "intersection", "union"],),
                "chroma_weight": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 10.0, "step": 0.05}),
                "matte_1_weight": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 10.0, "step": 0.05}),
                "matte_2_weight": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 10.0, "step": 0.05}),
                "matte_3_weight": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 10.0, "step": 0.05}),
            },
            "optional": {
                "matte_1": ("MASK",),
                "matte_2": ("MASK",),
                "matte_3": ("MASK",),
            },
        }

    RETURN_TYPES = ("MASK",)
    RETURN_NAMES = ("alpha_fused",)
    FUNCTION = "fuse"
    CATEGORY = CATEGORY

    def fuse(
        self,
        chroma_matte: torch.Tensor,
        mode: str,
        chroma_weight: float,
        matte_1_weight: float,
        matte_2_weight: float,
        matte_3_weight: float,
        matte_1: torch.Tensor | None = None,
        matte_2: torch.Tensor | None = None,
        matte_3: torch.Tensor | None = None,
    ):
        tensors = [chroma_matte]
        weights = [chroma_weight]
        for matte, weight in ((matte_1, matte_1_weight), (matte_2, matte_2_weight), (matte_3, matte_3_weight)):
            if matte is not None:
                matte = _resize_mask_batch(matte, chroma_matte[..., None].repeat(1, 1, 1, 3))
                tensors.append(matte)
                weights.append(weight)
        result = fuse_mattes([_to_numpy(t) for t in tensors], weights, mode=mode)
        return (_to_torch(result, chroma_matte),)


class H3ValidationBackgrounds:
    """Composite one selected frame over adversarial backgrounds for edge review."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "rgb": ("IMAGE",),
                "alpha": ("MASK",),
                "frame_index": ("INT", {"default": 0, "min": 0, "max": 9999}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("validation_backgrounds",)
    FUNCTION = "composite"
    CATEGORY = CATEGORY

    def composite(self, rgb: torch.Tensor, alpha: torch.Tensor, frame_index: int):
        alpha = _resize_mask_batch(alpha, rgb)
        index = min(frame_index, rgb.shape[0] - 1)
        fg = _to_numpy(rgb[index])
        a = _to_numpy(alpha[index])
        height, width = fg.shape[:2]
        yy, xx = np.indices((height, width))
        checker = np.where(((xx // 32 + yy // 32) % 2)[..., None] == 0, 0.25, 0.75)
        checker = np.repeat(checker, 3, axis=-1).astype(np.float32)
        backgrounds: list[np.ndarray] = [
            np.zeros(3, dtype=np.float32),
            np.ones(3, dtype=np.float32),
            np.full(3, 0.5, dtype=np.float32),
            np.asarray([1.0, 0.0, 0.0], dtype=np.float32),
            np.asarray([0.0, 1.0, 0.0], dtype=np.float32),
            checker,
        ]
        previews = np.stack([composite_over(fg, a, bg) for bg in backgrounds], axis=0)
        return (_to_torch(previews, rgb),)


class H3SaveRGBASequence:
    """Write lossless RGBA PNG frames and a machine-readable manifest."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "rgb": ("IMAGE",),
                "alpha": ("MASK",),
                "filename_prefix": ("STRING", {"default": "h3-bg-remove/rgba"}),
                "fps": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 120.0, "step": 1.0}),
                "key_hex": ("STRING", {"default": "#00FF41"}),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("manifest_path",)
    FUNCTION = "save"
    OUTPUT_NODE = True
    CATEGORY = CATEGORY

    def save(self, rgb: torch.Tensor, alpha: torch.Tensor, filename_prefix: str, fps: float, key_hex: str):
        import folder_paths

        alpha = _resize_mask_batch(alpha, rgb)
        rgb_np = np.clip(_to_numpy(rgb) * 255.0 + 0.5, 0, 255).astype(np.uint8)
        alpha_np = np.clip(_to_numpy(alpha) * 255.0 + 0.5, 0, 255).astype(np.uint8)
        height, width = rgb_np.shape[1:3]
        output_dir = folder_paths.get_output_directory()
        full_folder, filename, counter, subfolder, _ = folder_paths.get_save_image_path(
            filename_prefix, output_dir, width, height
        )
        run_name = f"{filename}_{counter:05d}"
        run_folder = Path(full_folder) / run_name
        run_folder.mkdir(parents=True, exist_ok=False)

        frame_names: list[str] = []
        for index, (color, matte) in enumerate(zip(rgb_np, alpha_np, strict=True)):
            rgba = np.dstack((color, matte))
            frame_name = f"frame_{index:05d}.png"
            Image.fromarray(rgba, mode="RGBA").save(run_folder / frame_name, compress_level=6)
            frame_names.append(frame_name)

        manifest: dict[str, Any] = {
            "schema": "h3-bg-remove/rgba-sequence/v1",
            "frameCount": len(frame_names),
            "fps": fps,
            "width": width,
            "height": height,
            "keyColor": normalize_hex_color(key_hex),
            "alpha": "straight",
            "frames": frame_names,
        }
        manifest_path = run_folder / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        relative_manifest = str(Path(subfolder) / run_name / "manifest.json").replace("\\", "/")
        preview = str(Path(subfolder) / run_name / frame_names[0]).replace("\\", "/")
        return {
            "ui": {
                "text": [relative_manifest],
                "images": [{"filename": Path(preview).name, "subfolder": str(Path(preview).parent), "type": "output"}],
            },
            "result": (relative_manifest,),
        }


NODE_CLASS_MAPPINGS = {
    "H3PrepareReferenceVideo": H3PrepareReferenceVideo,
    "H3AdaptiveChromaPlate": H3AdaptiveChromaPlate,
    "H3ChromaToMatte": H3ChromaToMatte,
    "H3FuseMattes": H3FuseMattes,
    "H3ValidationBackgrounds": H3ValidationBackgrounds,
    "H3SaveRGBASequence": H3SaveRGBASequence,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "H3PrepareReferenceVideo": "H3 Prepare Reference Video (24 fps)",
    "H3AdaptiveChromaPlate": "H3 Adaptive Chroma Plate",
    "H3ChromaToMatte": "H3 Chroma to Fractional Matte",
    "H3FuseMattes": "H3 Fuse Chroma + Neural Mattes",
    "H3ValidationBackgrounds": "H3 Matte Validation Backgrounds",
    "H3SaveRGBASequence": "H3 Save RGBA PNG Sequence",
}
