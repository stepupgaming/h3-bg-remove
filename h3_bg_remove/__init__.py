"""Core algorithms for the H3 chroma-to-RGBA experiment."""

from .core import (
    DEFAULT_KEY_PALETTE,
    align_h3_frame_count,
    choose_adaptive_key_color,
    chroma_to_rgba,
    composite_over,
    fuse_mattes,
    normalize_hex_color,
    parse_hex_color,
)

__all__ = [
    "DEFAULT_KEY_PALETTE",
    "align_h3_frame_count",
    "choose_adaptive_key_color",
    "chroma_to_rgba",
    "composite_over",
    "fuse_mattes",
    "normalize_hex_color",
    "parse_hex_color",
]
