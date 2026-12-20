import unittest

from scrollweave import (
    AlignOptions,
    AssembleTuning,
    Image,
    InvalidArgumentError,
    stitch_basic,
)


def photo(width, height):
    import math

    data = bytearray()
    for y in range(height):
        for x in range(width):
            r = (
                128
                + 60 * math.sin(x / 13.0)
                + 45 * math.cos(y / 17.0)
                + 20 * math.sin((x + y) / 7.0)
            )
            g = 110 + 55 * math.cos(x / 19.0 + y / 15.0) + 35 * math.sin(y / 11.0)
            b = 120 + 50 * math.sin((x - y) / 14.0) + 30 * math.cos(x / 9.0)
            if (x - 30) ** 2 + (y - 20) ** 2 < 64:
                r, g, b = 220, 70, 50
            if 40 < x < 58 and 8 < y < 30:
                r, g, b = 35, 55, 90
            data += bytes(
                (int(max(0, min(255, r))), int(max(0, min(255, g))), int(max(0, min(255, b))))
            )
    return Image(width, height, bytes(data))


def cut(image, x0, y0, x1, y1):
    rows = (
        image.rgb[(y * image.width + x0) * 3 : (y * image.width + x1) * 3] for y in range(y0, y1)
    )
    return Image(x1 - x0, y1 - y0, b''.join(rows))


class AssembleTuningTests(unittest.TestCase):
    def test_defaults_are_usable_and_exported(self):
        tuning = AssembleTuning()
        self.assertEqual(tuning.adjacency_min_fraction, 0.5)
        self.assertEqual(tuning.profile_seam_weight, 1.0)
        self.assertEqual(tuning.profile_gap_weight, 0.0)
        self.assertIsInstance(AlignOptions().tuning, AssembleTuning)

    def test_invalid_values_are_rejected(self):
        with self.assertRaises(InvalidArgumentError):
            AssembleTuning(adjacency_min_fraction=0.0)
        with self.assertRaises(InvalidArgumentError):
            AssembleTuning(profile_gap_weight=-0.1)
        with self.assertRaises(InvalidArgumentError):
            AssembleTuning(verify_fraction_floor=0.5, verify_fraction_ceiling=0.2)
        with self.assertRaises(InvalidArgumentError):
            AssembleTuning(adjacency_coarse_divisions=0.0)
        with self.assertRaises(InvalidArgumentError):
            AssembleTuning(edge_refine_iterations=0)
        with self.assertRaises(InvalidArgumentError):
            AlignOptions(tuning='default')

    def test_custom_tuning_reaches_the_assembler(self):
        page = photo(96, 72)
        pieces = [cut(page, 38, 0, 96, 72), cut(page, 0, 0, 38, 72)]
        tuning = AssembleTuning(adjacency_min_fraction=1.0, adjacency_max_cost=1.5)
        result = stitch_basic(pieces, options=AlignOptions(tuning=tuning))
        self.assertEqual((result.image.width, result.image.height), (96, 72))
        self.assertEqual(result.image.rgb, page.rgb)

    def test_disabling_adjacency_edges_breaks_exact_cut_layout(self):
        page = photo(96, 72)
        pieces = [cut(page, 0, 31, 96, 72), cut(page, 0, 0, 96, 31)]
        options = AlignOptions(tuning=AssembleTuning(min_edge_samples=10_000))
        with self.assertRaises(InvalidArgumentError):
            stitch_basic(pieces, options=options)


if __name__ == '__main__':
    unittest.main()
