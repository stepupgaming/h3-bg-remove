import unittest

import numpy as np

from h3_bg_remove.core import (
    align_h3_frame_count,
    choose_adaptive_key_color,
    chroma_to_rgba,
    composite_over,
    fuse_mattes,
    normalize_hex_color,
    parse_hex_color,
)


class CoreTests(unittest.TestCase):
    def test_hex_normalization_and_parsing(self):
        self.assertEqual(normalize_hex_color("0f4"), "#00FF44")
        self.assertTrue(np.allclose(parse_hex_color("#FF0000"), [1.0, 0.0, 0.0]))
        with self.assertRaises(ValueError):
            normalize_hex_color("not-a-color")

    def test_adaptive_key_avoids_dominant_green_subject(self):
        frames = np.zeros((2, 16, 16, 3), dtype=np.float32)
        frames[..., 1] = 1.0
        key, scores = choose_adaptive_key_color(frames, candidates=("#00FF00", "#FF00FF"))
        self.assertEqual(key, "#FF00FF")
        self.assertGreater(scores["#FF00FF"], scores["#00FF00"])

    def test_exact_key_is_transparent_and_foreground_is_opaque(self):
        key = parse_hex_color("#00FF41")
        frames = np.empty((1, 1, 2, 3), dtype=np.float32)
        frames[0, 0, 0] = key
        frames[0, 0, 1] = [1.0, 0.0, 0.0]
        _, alpha = chroma_to_rgba(frames, "#00FF41", inner_threshold=0.02, outer_threshold=0.12)
        self.assertAlmostEqual(float(alpha[0, 0, 0]), 0.0)
        self.assertAlmostEqual(float(alpha[0, 0, 1]), 1.0)

    def test_spill_recovery_improves_known_fractional_edge(self):
        key = parse_hex_color("#00FF41")
        original = np.asarray([0.65, 0.20, 0.08], dtype=np.float32)
        true_alpha = 0.55
        composite = true_alpha * original + (1.0 - true_alpha) * key
        raw = np.asarray(composite).reshape(1, 1, 1, 3)
        recovered, estimated_alpha = chroma_to_rgba(raw, "#00FF41", inner_threshold=0.0, outer_threshold=0.45)
        if estimated_alpha.item() > 0.08:
            before = np.linalg.norm(composite - original)
            after = np.linalg.norm(recovered.reshape(3) - original)
            self.assertLess(after, before)

    def test_matte_fusion_modes(self):
        a = np.zeros((1, 2, 2), dtype=np.float32)
        b = np.ones_like(a)
        weighted = fuse_mattes([a, b], [1.0, 3.0])
        self.assertTrue(np.allclose(weighted, 0.75))
        self.assertTrue(np.allclose(fuse_mattes([a, b], mode="intersection"), 0.0))
        self.assertTrue(np.allclose(fuse_mattes([a, b], mode="union"), 1.0))

    def test_composite_and_h3_frame_grid(self):
        fg = np.ones((1, 1, 3), dtype=np.float32)
        alpha = np.asarray([[0.25]], dtype=np.float32)
        result = composite_over(fg, alpha, [0.0, 0.0, 0.0])
        self.assertTrue(np.allclose(result, 0.25))
        self.assertEqual(align_h3_frame_count(124), 124)
        self.assertEqual(align_h3_frame_count(130, direction="down"), 124)
        self.assertEqual(align_h3_frame_count(130, direction="up"), 141)


if __name__ == "__main__":
    unittest.main()
