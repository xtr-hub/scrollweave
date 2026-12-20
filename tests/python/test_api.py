import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scrollweave import (
    AlignOptions,
    Image,
    ImageFormatError,
    ImageIOError,
    InvalidArgumentError,
    LayeredOptions,
    NativeError,
    NativeUnavailable,
    PlanOptions,
    PriorMasks,
    UnsupportedFormatError,
    Viewport,
    compose,
    stitch_basic,
    stitch_layered,
)
from scrollweave._binding import _load

ROOT = Path(__file__).resolve().parents[2]
try:
    _load()
    HAS_NATIVE = True
except (NativeUnavailable, OSError):
    HAS_NATIVE = False


def texture_image(w, h):
    return Image(
        w,
        h,
        bytes(
            (x * 17 + y * 11 + (x * y) % 173 + ch * 53) % 256
            for y in range(h)
            for x in range(w)
            for ch in range(3)
        ),
    )


def crop_rows(source, top, height):
    start = top * source.width * 3
    return Image(source.width, height, source.rgb[start : start + height * source.width * 3])


def dirty_count(result, truth):
    """Count wrong non-white pixels whose largest channel difference is >= 8.

    crop_ui cleans stationary UI with the learned predictor and may blank
    UI-adjacent regions, so a clean page is measured by residue rather than
    exact equality. White pixels are accepted blanking.
    """
    width = min(result.width, truth.width)
    height = min(result.height, truth.height)
    count = 0
    for y in range(height):
        for x in range(width):
            i = (y * result.width + x) * 3
            j = (y * truth.width + x) * 3
            out = result.rgb[i : i + 3]
            ref = truth.rgb[j : j + 3]
            if out == ref or out == b'\xff\xff\xff':
                continue
            if max(abs(out[k] - ref[k]) for k in range(3)) >= 8:
                count += 1
    return count


class PythonInterfaceTests(unittest.TestCase):
    def test_image_rgb_validation(self):
        frame = Image(2, 1, b'\xff\x00\x00' * 2)
        self.assertEqual(len(frame), 6)
        with self.assertRaises(ValueError):
            Image(2, 2, b'abc')
        with self.assertRaises(ValueError):
            Image(0, 1, b'')

    def test_option_validation(self):
        with self.assertRaises(ValueError):
            AlignOptions(min_overlap=1.2)
        with self.assertRaises(ValueError):
            AlignOptions(min_match_score=-1)
        with self.assertRaises(ValueError):
            LayeredOptions(appearance_threshold=2)
        with self.assertRaises(ValueError):
            PlanOptions(count=-1)
        with self.assertRaises(ValueError):
            Viewport(22, 10)
        with self.assertRaises(ValueError):
            PriorMasks(2, 2, (b'abc',))

    def test_stitch_pre_native_validation(self):
        image = Image(1, 1, b'abc')
        with self.assertRaises(ValueError):
            stitch_layered([image], scroll=[0, 2])
        with self.assertRaises(ValueError):
            stitch_layered([image], scroll=[(0, 0)])
        with self.assertRaises(ValueError):
            stitch_basic([image], positions=[0, 2])
        with self.assertRaises(TypeError):
            stitch_basic([object()])

    def test_mask_predictor_argument_validation(self):
        from scrollweave.mask_model import predict_ui_masks

        image = Image(2, 2, b'\x00' * 12)
        with self.assertRaises(InvalidArgumentError):
            predict_ui_masks([])
        with self.assertRaises(InvalidArgumentError):
            predict_ui_masks([image], threshold=0.0)
        with self.assertRaises(InvalidArgumentError):
            predict_ui_masks([image], vote_fraction=0.0)
        with self.assertRaises(InvalidArgumentError):
            predict_ui_masks([image], vote_fraction=1.5)
        with self.assertRaises(InvalidArgumentError):
            predict_ui_masks([image, Image(2, 3, b'\x00' * 18)])

    def test_compose_validation(self):
        image = Image(1, 1, b'abc')
        with self.assertRaises(ValueError):
            compose([image], layout='what')
        with self.assertRaises(ValueError):
            compose([image], background=(1, 2, 300))
        with self.assertRaises(ValueError):
            compose([image], gap=-1)

    def test_exception_hierarchy_and_context(self):
        self.assertTrue(issubclass(InvalidArgumentError, ValueError))
        self.assertTrue(issubclass(ImageIOError, OSError))
        self.assertTrue(issubclass(UnsupportedFormatError, ValueError))
        self.assertTrue(issubclass(ImageFormatError, ValueError))
        self.assertTrue(issubclass(NativeError, RuntimeError))
        image = Image(1, 1, b'abc')
        with self.assertRaises(InvalidArgumentError) as caught:
            stitch_layered([image], scroll=[0], viewport=Viewport(0, 2))
        message = str(caught.exception)
        self.assertIn('viewport bottom 2', message)
        self.assertIn('frame height 1', message)

    def test_auto_scroll_positions(self):
        width, height, frame_height = 100, 240, 120
        page = Image(
            width,
            height,
            bytes(
                (x * 17 + y * 29 + ch * 41 + (x * y) % 67) % 256
                for y in range(height)
                for x in range(width)
                for ch in range(3)
            ),
        )
        frames = [
            Image(
                width,
                frame_height,
                page.rgb[offset * width * 3 : (offset + frame_height) * width * 3],
            )
            for offset in (0, frame_height // 2, frame_height)
        ]
        result = stitch_layered(frames)
        self.assertEqual((result.image.width, result.image.height), (width, height))
        self.assertEqual(result.image.rgb, page.rgb)

    def test_unmatched_scroll_position_is_interpolated(self):
        from scrollweave.api import _estimate_scroll

        frames = [Image(10, 20, b'\x00' * 600) for _ in range(4)]
        estimated = SimpleNamespace(positions=((0, 0), (0, 100), None, (0, 300)))
        with patch('scrollweave._binding.stitch_basic', return_value=estimated):
            positions = _estimate_scroll(frames)
        self.assertEqual(positions, (0, 100, 200, 300))

    def test_auto_detects_inner_scrolling_pane(self):
        from scrollweave.api import _detect_inner_scroll_region

        width, height = 240, 200
        header, left, right, bottom = 20, 40, 40, 20
        page = Image(
            width,
            300,
            bytes(
                (x * 17 + y * 29 + ch * 41 + (x * y) % 67) % 256
                for y in range(300)
                for x in range(width)
                for ch in range(3)
            ),
        )

        def frame(scroll):
            data = bytearray()
            for y in range(height):
                for x in range(width):
                    if y < header or x < left or x >= width - right or y >= height - bottom:
                        color = ((x * 3 + y * 5) % 60 + 20,) * 3
                    else:
                        source = (scroll + y - header) * width + x
                        offset = source * 3
                        color = page.rgb[offset : offset + 3]
                    data.extend(color)
            return Image(width, height, bytes(data))

        frames = [frame(scroll) for scroll in (0, 50, 100)]
        region = _detect_inner_scroll_region(frames)
        self.assertIsNotNone(region)
        self.assertLessEqual(region[0], left)
        self.assertLessEqual(region[1], header)
        self.assertGreaterEqual(region[2], width - right)
        self.assertGreaterEqual(region[3], height - bottom)
        result = stitch_layered(frames)
        self.assertGreater(result.image.height, height)
        self.assertLess(result.image.width, width)


@unittest.skipUnless(HAS_NATIVE, 'Rust cdylib not built in this environment')
class ActualRustIntegrationTests(unittest.TestCase):
    def test_compose_and_codec(self):
        red = Image(16, 12, b'\xff\x00\x00' * (16 * 12))
        blue = Image(16, 13, b'\x00\x00\xff' * (16 * 13))
        result = compose([red, blue], gap=1)
        self.assertEqual((result.width, result.height), (16, 26))
        self.assertEqual(result.rgb[:3], b'\xff\x00\x00')
        with tempfile.TemporaryDirectory() as d:
            file = Path(d) / 'frame.png'
            result.save(file)
            self.assertEqual(Image.open(file), result)

    def test_exact_reconstruction_from_known_positions(self):
        w, h = 32, 80
        source = Image(
            w,
            h,
            bytes(
                (x * 9 + y * 7 + ch * 13) % 256
                for y in range(h)
                for x in range(w)
                for ch in range(3)
            ),
        )
        frames = []
        for offset in [0, 20, 40]:
            source_y = offset * w * 3
            frames.append(Image(w, 40, source.rgb[source_y : source_y + 40 * w * 3]))
        result = stitch_basic(
            frames,
            positions=[0, 20, 40],
            viewport=Viewport(0, 40),
            options=AlignOptions(auto_trim=False),
        )
        self.assertEqual((result.image.width, result.image.height), (w, h))
        self.assertEqual(result.image.rgb, source.rgb)
        self.assertEqual(result.positions, ((0, 0), (0, 20), (0, 40)))
        self.assertEqual(result.viewport, Viewport(0, 40))

    def test_unordered_shuffled_input_recover(self):
        source = texture_image(40, 200)
        frames = [crop_rows(source, o, 120) for o in (0, 40, 80)]
        shuffled = [frames[2], frames[0], frames[1]]
        result = stitch_basic(
            shuffled,
            options=AlignOptions(auto_trim=False, unordered=True),
        )
        self.assertEqual(result.image.rgb, source.rgb)

    def test_place_only_reproduces_source_pixels(self):
        source = texture_image(40, 200)
        frames = [crop_rows(source, o, 120) for o in (0, 40, 80)]
        result = stitch_basic(
            frames,
            positions=[0, 40, 80],
            options=AlignOptions(auto_trim=False, place_only=True),
        )
        self.assertEqual(result.image.rgb, source.rgb)
        self.assertGreater(result.confidence, 0.0)

    def test_crop_ui_removes_fixed_bands(self):
        w, h, head, foot, rail = 40, 120, 12, 8, 6
        content_h = h - head - foot
        doc = texture_image(w - rail, 200)
        frames = []
        for origin in (0, 40, 80):
            content = crop_rows(doc, origin, content_h)
            data = bytearray(w * h * 3)
            for y in range(content_h):
                for x in range(w - rail):
                    src = (y * (w - rail) + x) * 3
                    dst = ((head + y) * w + rail + x) * 3
                    data[dst : dst + 3] = content.rgb[src : src + 3]
            for y in range(head):
                for x in range(w):
                    dst = (y * w + x) * 3
                    data[dst : dst + 3] = bytes((10, 10, 10))
            for y in range(h - foot, h):
                for x in range(w):
                    dst = (y * w + x) * 3
                    data[dst : dst + 3] = bytes((10, 10, 10))
            for y in range(h):
                for x in range(rail):
                    dst = (y * w + x) * 3
                    data[dst : dst + 3] = bytes((200, 0, 0))
            frames.append(Image(w, h, bytes(data)))
        result = stitch_basic(frames, options=AlignOptions(auto_trim=False, crop_ui=True))
        self.assertEqual(result.image.width, w - rail)
        self.assertEqual(dirty_count(result.image, crop_rows(doc, 0, 180)), 0)

    def test_unordered_crop_ui_place_only_combine(self):
        w, h, head, foot, rail = 40, 120, 12, 8, 6
        content_h = h - head - foot
        doc = texture_image(w - rail, 200)
        frames = []
        for origin in (0, 40, 80):
            content = crop_rows(doc, origin, content_h)
            data = bytearray(w * h * 3)
            for y in range(content_h):
                for x in range(w - rail):
                    src = (y * (w - rail) + x) * 3
                    dst = ((head + y) * w + rail + x) * 3
                    data[dst : dst + 3] = content.rgb[src : src + 3]
            for y in range(head):
                for x in range(w):
                    dst = (y * w + x) * 3
                    data[dst : dst + 3] = bytes((10, 10, 10))
            for y in range(h - foot, h):
                for x in range(w):
                    dst = (y * w + x) * 3
                    data[dst : dst + 3] = bytes((10, 10, 10))
            for y in range(h):
                for x in range(rail):
                    dst = (y * w + x) * 3
                    data[dst : dst + 3] = bytes((200, 0, 0))
            frames.append(Image(w, h, bytes(data)))
        shuffled = [frames[2], frames[0], frames[1]]
        result = stitch_basic(
            shuffled,
            options=AlignOptions(auto_trim=False, unordered=True, crop_ui=True, place_only=True),
        )
        self.assertEqual(result.image.width, w - rail)
        self.assertEqual(dirty_count(result.image, crop_rows(doc, 0, 180)), 0)

    def test_crop_ui_without_torch_falls_back_to_place_only(self):
        source = texture_image(40, 200)
        frames = [crop_rows(source, o, 120) for o in (0, 40, 80)]
        with patch(
            'scrollweave.mask_model.predict_ui_masks',
            side_effect=ModuleNotFoundError("No module named 'torch'"),
        ):
            result = stitch_basic(frames, options=AlignOptions(auto_trim=False, crop_ui=True))
        self.assertEqual(dirty_count(result.image, crop_rows(source, 0, 180)), 0)

    def test_confidence_reported_without_diagnostics(self):
        source = texture_image(40, 200)
        frames = [crop_rows(source, o, 120) for o in (0, 40, 80)]
        result = stitch_basic(
            frames,
            positions=[0, 40, 80],
            options=AlignOptions(auto_trim=False),
            diagnostics=False,
        )
        self.assertIsNone(result.diagnostics)
        self.assertGreater(result.confidence, 0.0)
        self.assertLessEqual(result.confidence, 1.0)
        self.assertGreater(result.support_fraction, 0.0)
        self.assertEqual(result.unverified_fraction, 0.0)

    def test_ui_masks_produce_clean_white_blanks(self):
        w = 8
        doc = Image(
            w,
            20,
            bytes(
                (x * 17 + y * 13 + ch * 29) % 256
                for y in range(20)
                for x in range(w)
                for ch in range(3)
            ),
        )
        top = Image(w, 12, doc.rgb[: w * 12 * 3])
        bottom = Image(w, 12, doc.rgb[8 * w * 3 :])
        mask_top = bytes([255] * (w * 4) + [0] * (w * 8))
        mask_bottom = bytes([0] * (w * 8) + [255] * (w * 4))
        result = stitch_basic(
            [top, bottom],
            positions=[0, 8],
            viewport=(0, 12),
            options=AlignOptions(auto_trim=False),
            ui_masks=PriorMasks(w, 12, (mask_top, mask_bottom)),
        )
        self.assertEqual((result.image.width, result.image.height), (w, 20))
        white = bytes([255] * (w * 3))
        expected = white * 4 + doc.rgb[4 * w * 3 : 16 * w * 3] + white * 4
        self.assertEqual(result.image.rgb, expected)

    def test_stitch_basic_validates_ui_masks(self):
        image = Image(4, 4, b'\x00\x00\x00' * 16)
        masks = PriorMasks(4, 4, (b'\x00' * 16, b'\x00' * 16))
        with self.assertRaises(InvalidArgumentError):
            stitch_basic([image], ui_masks=masks)
        with self.assertRaises(InvalidArgumentError):
            stitch_basic([image], ui_masks=object())
        with self.assertRaises(InvalidArgumentError):
            stitch_basic([image], ui_masks=masks, mask_model=True)
        mismatched = Image(4, 6, b'\x00\x00\x00' * 24)
        with self.assertRaises(InvalidArgumentError):
            stitch_basic([image, mismatched], ui_masks=masks)

    def test_decode_shipped_png(self):
        image = Image.open(ROOT / 'fixtures' / 'compressed_rgb.png')
        self.assertEqual((image.width, image.height), (97, 81))

    def test_image_file_errors_are_contextual(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            missing = root / 'missing.png'
            with self.assertRaises(ImageIOError) as caught:
                Image.open(missing)
            message = str(caught.exception)
            self.assertIn(str(missing), message)
            self.assertIn('not found', message.lower())

            unsupported = root / 'notes.txt'
            unsupported.write_text('not an image', encoding='utf-8')
            with self.assertRaises(UnsupportedFormatError) as caught:
                Image.open(unsupported)
            self.assertIn(str(unsupported), str(caught.exception))

            corrupt = root / 'corrupt.png'
            corrupt.write_bytes(b'\x89PNG\r\n\x1a\n' + b'bad')
            with self.assertRaises(ImageFormatError) as caught:
                Image.open(corrupt)
            self.assertIn(str(corrupt), str(caught.exception))

            image = Image(2, 2, b'\x00\x00\x00' * 4)
            with self.assertRaises(UnsupportedFormatError) as caught:
                image.save(root / 'frame.webp')
            self.assertIn('frame.webp', str(caught.exception))
            self.assertIn('.png', str(caught.exception))

            with self.assertRaises(ImageIOError) as caught:
                image.save(root / 'missing-dir' / 'frame.png')
            self.assertIn('missing-dir', str(caught.exception))


if __name__ == '__main__':
    unittest.main()
