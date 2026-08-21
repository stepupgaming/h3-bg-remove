"""Pure NumPy implementation of adaptive chroma selection and extraction.

Arrays use float RGB in [0, 1]. Video arrays are [T, H, W, 3] and masks are
[T, H, W]. Keeping this module independent from ComfyUI makes the numerical
parts easy to test and reuse in a CLI or another host.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np


DEFAULT_KEY_PALETTE: tuple[str, ...] = (
    "#00FF41",  # saturated green, offset from exactly #00ff00
    "#FF00FF",  # magenta
    "#00E5FF",  # cyan
    "#2F00FF",  # blue-violet
    "#FFFF00",  # yellow
    "#FF3B00",  # orange-red
)


def normalize_hex_color(value: str) -> str:
    """Return an uppercase #RRGGBB string or raise ValueError."""

    value = value.strip()
    if value.startswith("#"):
        value = value[1:]
    if len(value) == 3:
        value = "".join(ch * 2 for ch in value)
    if len(value) != 6 or any(ch not in "0123456789abcdefABCDEF" for ch in value):
        raise ValueError(f"Invalid RGB hex color: {value!r}")
    return f"#{value.upper()}"


def parse_hex_color(value: str) -> np.ndarray:
    """Parse #RRGGBB into float32 sRGB."""

    value = normalize_hex_color(value)[1:]
    return np.asarray([int(value[i : i + 2], 16) / 255.0 for i in (0, 2, 4)], dtype=np.float32)


def rgb_to_hex(rgb: Sequence[float]) -> str:
    values = np.clip(np.rint(np.asarray(rgb) * 255.0), 0, 255).astype(np.uint8)
    return "#" + "".join(f"{int(v):02X}" for v in values[:3])


def _srgb_to_linear(rgb: np.ndarray) -> np.ndarray:
    rgb = np.asarray(rgb, dtype=np.float32)
    return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)


def srgb_to_oklab(rgb: np.ndarray) -> np.ndarray:
    """Convert an array whose last axis is sRGB to OKLab."""

    linear = _srgb_to_linear(np.clip(rgb, 0.0, 1.0))
    r, g, b = np.moveaxis(linear, -1, 0)
    l = 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b
    m = 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b
    s = 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b
    l_, m_, s_ = np.cbrt(l), np.cbrt(m), np.cbrt(s)
    result = np.stack(
        (
            0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_,
            1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_,
            0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_,
        ),
        axis=-1,
    )
    return result.astype(np.float32, copy=False)


def _sample_foreground_colors(
    frames: np.ndarray,
    foreground_mask: np.ndarray | None,
    max_samples: int,
) -> np.ndarray:
    frames = np.asarray(frames, dtype=np.float32)
    if frames.ndim == 3:
        frames = frames[None, ...]
    if frames.ndim != 4 or frames.shape[-1] < 3:
        raise ValueError("frames must have shape [T,H,W,C] with at least three channels")
    colors = np.clip(frames[..., :3], 0.0, 1.0).reshape(-1, 3)

    if foreground_mask is not None:
        mask = np.asarray(foreground_mask)
        if mask.ndim == 2:
            mask = mask[None, ...]
        if mask.shape != frames.shape[:3]:
            raise ValueError(f"mask shape {mask.shape} does not match frames {frames.shape[:3]}")
        selected = mask.reshape(-1) > 0.25
        if selected.any():
            colors = colors[selected]

    if colors.shape[0] > max_samples:
        # Deterministic coverage across the full clip; no RNG means identical jobs
        # choose the same plate regardless of process or machine.
        indices = np.linspace(0, colors.shape[0] - 1, max_samples, dtype=np.int64)
        colors = colors[indices]
    return colors


def choose_adaptive_key_color(
    frames: np.ndarray,
    foreground_mask: np.ndarray | None = None,
    candidates: Iterable[str] = DEFAULT_KEY_PALETTE,
    *,
    max_samples: int = 120_000,
    guard_percentile: float = 2.0,
) -> tuple[str, dict[str, float]]:
    """Choose the candidate farthest from the subject's important colors.

    The score is a low-percentile OKLab distance, not the least-frequent RGB
    value. A low percentile ignores a handful of noisy pixels while still
    rejecting a key color that appears on a meaningful part of the subject.
    """

    candidate_list = [normalize_hex_color(c) for c in candidates]
    if not candidate_list:
        raise ValueError("at least one key-color candidate is required")
    colors = _sample_foreground_colors(frames, foreground_mask, max_samples)
    color_lab = srgb_to_oklab(colors)

    scores: dict[str, float] = {}
    for key in candidate_list:
        key_lab = srgb_to_oklab(parse_hex_color(key))
        distances = np.linalg.norm(color_lab - key_lab, axis=-1)
        guard = float(np.percentile(distances, guard_percentile))
        broad = float(np.percentile(distances, 20.0))
        scores[key] = 0.75 * guard + 0.25 * broad
    winner = max(candidate_list, key=lambda item: scores[item])
    return winner, scores


def smoothstep(edge0: float, edge1: float, value: np.ndarray) -> np.ndarray:
    if edge1 <= edge0:
        raise ValueError("outer threshold must be greater than inner threshold")
    x = np.clip((value - edge0) / (edge1 - edge0), 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def chroma_to_rgba(
    frames: np.ndarray,
    key_color: str,
    *,
    inner_threshold: float = 0.035,
    outer_threshold: float = 0.18,
    alpha_gamma: float = 1.0,
    recover_foreground: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Derive fractional alpha from OKLab distance and remove key spill.

    When H3 produces a genuinely composited edge C = aF + (1-a)K, the optional
    recovery step solves for F. It is deliberately disabled near alpha=0 where
    the equation is unstable.
    """

    frames = np.asarray(frames, dtype=np.float32)
    if frames.ndim == 3:
        frames = frames[None, ...]
    rgb = np.clip(frames[..., :3], 0.0, 1.0)
    key = parse_hex_color(key_color)
    distance = np.linalg.norm(srgb_to_oklab(rgb) - srgb_to_oklab(key), axis=-1)
    alpha = smoothstep(inner_threshold, outer_threshold, distance)
    if alpha_gamma <= 0:
        raise ValueError("alpha_gamma must be positive")
    alpha = np.power(alpha, alpha_gamma).astype(np.float32)

    foreground = rgb.copy()
    if recover_foreground:
        safe_alpha = np.maximum(alpha[..., None], 0.08)
        recovered = (rgb - (1.0 - alpha[..., None]) * key) / safe_alpha
        strength = smoothstep(0.08, 0.35, alpha)[..., None]
        foreground = rgb * (1.0 - strength) + np.clip(recovered, 0.0, 1.0) * strength
        foreground[alpha < 0.01] = 0.0
    return foreground.astype(np.float32), alpha.astype(np.float32)


def fuse_mattes(
    mattes: Sequence[np.ndarray],
    weights: Sequence[float] | None = None,
    *,
    mode: str = "weighted",
) -> np.ndarray:
    """Fuse chroma and optional neural mattes into one confidence matte."""

    if not mattes:
        raise ValueError("at least one matte is required")
    arrays = [np.clip(np.asarray(m, dtype=np.float32), 0.0, 1.0) for m in mattes]
    if any(a.shape != arrays[0].shape for a in arrays[1:]):
        raise ValueError("all mattes must have the same shape")
    stack = np.stack(arrays, axis=0)
    if mode == "median":
        return np.median(stack, axis=0).astype(np.float32)
    if mode == "intersection":
        return np.min(stack, axis=0)
    if mode == "union":
        return np.max(stack, axis=0)
    if mode != "weighted":
        raise ValueError(f"unknown matte fusion mode: {mode}")
    if weights is None:
        weights = [1.0] * len(arrays)
    weights_array = np.asarray(weights, dtype=np.float32)
    if weights_array.shape != (len(arrays),) or np.any(weights_array < 0) or weights_array.sum() <= 0:
        raise ValueError("weights must be non-negative and include at least one positive value")
    weights_array /= weights_array.sum()
    return np.tensordot(weights_array, stack, axes=(0, 0)).astype(np.float32)


def composite_over(foreground: np.ndarray, alpha: np.ndarray, background: Sequence[float] | np.ndarray) -> np.ndarray:
    foreground = np.asarray(foreground, dtype=np.float32)
    alpha = np.asarray(alpha, dtype=np.float32)[..., None]
    background_array = np.asarray(background, dtype=np.float32)
    return np.clip(foreground * alpha + background_array * (1.0 - alpha), 0.0, 1.0)


def align_h3_frame_count(frame_count: int, *, direction: str = "down") -> int:
    """Snap to H3's 17k+5 pixel-frame grid."""

    if frame_count < 5:
        return 5
    remainder = (frame_count - 5) % 17
    if remainder == 0:
        return frame_count
    if direction == "down":
        return max(5, frame_count - remainder)
    if direction == "up":
        return frame_count + (17 - remainder)
    raise ValueError("direction must be 'down' or 'up'")
