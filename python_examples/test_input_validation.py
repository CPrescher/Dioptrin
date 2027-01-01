"""Invalid Python input raises ValueError/TypeError, never a Rust panic, and is
never silently swallowed by the streaming batch APIs.

Synthetic geometry and arrays only; TIFF inputs are written to a temporary
directory with tifffile. No reference data or network needed.
"""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import tifffile

import dioptrin

PONI = dict(pixel1=1e-4, pixel2=1e-4, distance=0.1, poni1=0.0032, poni2=0.0048, wavelength=1e-10)
SHAPE = (64, 96)
IMAGE = np.random.default_rng(0).random(SHAPE) * 100
GOOD = IMAGE
BAD = IMAGE.astype(np.int64)


def integrator(poni=PONI, **kw):
    return dioptrin.Integrator.from_poni_dict(dict(poni), **kw)


def write_raw_tiff(path, image, photometric, samples):
    """Uncompressed little-endian u8 TIFF with SamplesPerPixel `samples` but
    a single BitsPerSample value, which tifffile cannot write."""
    import struct

    height, width = image.shape[:2]
    data = np.ascontiguousarray(image, np.uint8).tobytes()
    tags = sorted(
        [(256, 3, width), (257, 3, height), (258, 3, 8), (259, 3, 1), (262, 3, photometric),
         (277, 3, samples), (278, 3, height), (279, 4, len(data)), (273, 4, 0)]
    )
    offset = 8 + 2 + 12 * len(tags) + 4
    out = b"II" + struct.pack("<HIH", 42, 8, len(tags))
    for tag, kind, value in tags:
        value = offset if tag == 273 else value
        out += struct.pack("<HHI", tag, kind, 1)
        out += struct.pack("<HH", value, 0) if kind == 3 else struct.pack("<I", value)
    Path(path).write_bytes(out + struct.pack("<I", 0) + data)


def write_tiff(directory, image):
    # TIFF input follows Dioptrin's vertical-flip convention.
    path = Path(directory) / f"frame_{len(list(Path(directory).iterdir()))}.tif"
    tifffile.imwrite(path, np.ascontiguousarray(image[::-1]))
    return str(path)


class StreamingBatchErrorTests(unittest.TestCase):
    """Item 1: bad items and iterator exceptions reach the caller."""

    def test_list_of_wrong_dtype_raises_up_front(self):
        ai = integrator()
        with self.assertRaisesRegex(TypeError, r"images\[0\].*float64.*int64"):
            ai.batch1d_iter([BAD, BAD], 10)
        with self.assertRaisesRegex(TypeError, r"images\[1\].*float64"):
            ai.batch2d_iter([GOOD, BAD], 10, 8)
        with self.assertRaisesRegex(TypeError, r"images\[2\].*got int"):
            ai.batch1d_iter([GOOD, GOOD, 5], 10)
        with self.assertRaisesRegex(ValueError, r"images\[1\].*contiguous"):
            ai.batch1d_iter([GOOD, GOOD[:, ::2]], 10)

    def check_bad_generator_item(self, make_iter):
        def frames():
            yield GOOD
            yield GOOD
            yield BAD
            yield GOOD

        it = make_iter(frames())
        first = [next(it), next(it)]
        self.assertTrue(all(r.is_ok() for r in first), [r.error for r in first])
        with self.assertRaisesRegex(TypeError, r"images\[2\].*float64.*int64"):
            next(it)
        with self.assertRaises(StopIteration):
            next(it)

    def test_bad_generator_item_raises_after_earlier_results(self):
        ai = integrator()
        self.check_bad_generator_item(lambda g: ai.batch1d_iter(g, 10))
        self.check_bad_generator_item(lambda g: ai.batch1d_iter(g, 10, errors=True))
        self.check_bad_generator_item(lambda g: ai.batch1d_iter(g, 10, azimuthal_std=True))
        self.check_bad_generator_item(lambda g: ai.batch2d_iter(g, 10, 8))
        self.check_bad_generator_item(
            lambda g: ai.batch2d_iter(g, 10, 8, azimuthal_range=(0.0, 1.0)))

    def test_generator_exception_propagates(self):
        def frames():
            yield GOOD
            raise KeyError("boom")

        ai = integrator()
        for make in (lambda: ai.batch1d_iter(frames(), 10),
                     lambda: ai.batch2d_iter(frames(), 10, 8, errors=True)):
            it = make()
            self.assertTrue(next(it).is_ok())
            with self.assertRaisesRegex(KeyError, "boom"):
                next(it)

    def test_valid_mixed_list_streams_like_arrays(self):
        ai = integrator()
        with tempfile.TemporaryDirectory() as directory:
            path = write_tiff(directory, IMAGE)
            mixed = list(ai.batch1d_iter([path, GOOD], 10))
        arrays = list(ai.batch1d_iter([GOOD, GOOD], 10))
        self.assertEqual(len(mixed), 2)
        for got, want in zip(mixed, arrays):
            self.assertTrue(got.is_ok(), got.error)
            np.testing.assert_allclose(got.result.intensity, want.result.intensity)


class MaskShapeTests(unittest.TestCase):
    """Item 2: an image that does not match the mask raises ValueError."""

    def test_every_image_entry_point(self):
        ai = integrator()
        ai.set_mask(np.zeros((32, 32), np.uint8))
        message = r"\(64, 96\) does not match mask shape \(32, 32\)"
        calls = {
            "integrate1d": lambda: ai.integrate1d(GOOD, 10),
            "integrate1d std": lambda: ai.integrate1d(GOOD, 10, azimuthal_std=True),
            "integrate2d": lambda: ai.integrate2d(GOOD, 10, 8),
            "integrate2d errors": lambda: ai.integrate2d(GOOD, 10, 8, errors=True),
            "integrate2d range": lambda: ai.integrate2d(GOOD, 10, 8, azimuthal_range=(0, 1)),
            "batch1d": lambda: ai.batch1d([GOOD], 10),
            "batch1d errors": lambda: ai.batch1d([GOOD], 10, errors=True),
            "batch1d_iter": lambda: ai.batch1d_iter([GOOD], 10),
            "batch2d_iter": lambda: ai.batch2d_iter([GOOD], 10, 8),
        }
        for name, call in calls.items():
            with self.subTest(name), self.assertRaisesRegex(ValueError, message):
                call()

        with tempfile.TemporaryDirectory() as directory:
            path = write_tiff(directory, IMAGE)
            with self.assertRaisesRegex(ValueError, message):
                ai.integrate1d(path, 10)
            with self.assertRaisesRegex(ValueError, message):
                ai.integrate2d(path, 10, 8)

        it = ai.batch1d_iter(iter([GOOD]), 10)
        with self.assertRaisesRegex(ValueError, r"images\[0\] shape"):
            next(it)

        # The integrator stays usable with a matching image.
        self.assertTrue(ai.batch1d([np.ones((32, 32))], 10)[0].is_ok())

    def test_tiff_batches_fail_per_item_with_both_shapes(self):
        """Issue 39: TIFF paths are read inside the workers, so a mask
        mismatch is a per-item error naming both shapes (not "integration
        worker panicked"), and the matching files still integrate."""
        message = "image shape (64, 96) does not match mask shape (32, 32)"
        with tempfile.TemporaryDirectory() as directory:
            other = write_tiff(directory, np.ones((32, 32)))
            bad = write_tiff(directory, IMAGE)
            paths = [other, bad, other, bad]
            for mode in ("fixed", "dynamic"):
                ai = integrator(mask_mode=mode)
                ai.set_mask(np.zeros((32, 32), np.uint8))
                calls = {
                    "batch1d": lambda: ai.batch1d(paths, 10),
                    "batch1d errors": lambda: ai.batch1d(paths, 10, errors=True),
                    "batch1d std": lambda: ai.batch1d(paths, 10, azimuthal_std=True),
                    "batch2d": lambda: ai.batch2d(paths, 10, 8),
                    "batch2d errors": lambda: ai.batch2d(paths, 10, 8, errors=True),
                    "batch2d range": lambda: ai.batch2d(paths, 10, 8, azimuthal_range=(0, 1)),
                    "batch1d_iter": lambda: list(ai.batch1d_iter(paths, 10)),
                    "batch1d_iter errors": lambda: list(ai.batch1d_iter(paths, 10, errors=True)),
                    "batch1d_iter std": lambda: list(ai.batch1d_iter(paths, 10, azimuthal_std=True)),
                    "batch1d_iter generator": lambda: list(ai.batch1d_iter(iter(paths), 10)),
                    "batch2d_iter": lambda: list(ai.batch2d_iter(paths, 10, 8)),
                    "batch2d_iter generator": lambda: list(ai.batch2d_iter(iter(paths), 10, 8)),
                    "batch2d_iter range": lambda: list(
                        ai.batch2d_iter(paths, 10, 8, azimuthal_range=(0, 1))
                    ),
                }
                for name, call in calls.items():
                    with self.subTest(mode=mode, call=name):
                        results = call()
                        self.assertEqual([r.filename for r in results], paths)
                        self.assertEqual(
                            [r.error for r in results], [None, message, None, message]
                        )
                        self.assertTrue(results[0].is_ok() and results[2].is_ok())

    def test_colour_tiffs_are_rejected_on_every_path(self):
        """Issue 58: colour TIFFs (RGB, RGBA, CMYK, also as the first page of a
        multi-page file, or declared as grayscale with SamplesPerPixel 3 and
        one BitsPerSample value) used to integrate the first rows x cols samples of
        the interleaved buffer. They are now rejected on every path with an
        error naming the photometric interpretation, samples per pixel and
        shape, whether or not a mask is set and whatever its shape; files
        the decoder cannot open with 2 or 5+ samples per pixel, or with a
        palette, get the same explanation. Other files in a batch still
        integrate, and nothing reports a worker panic."""
        rng = np.random.default_rng(1)
        shape = (32, 48)
        only = "only single-channel (grayscale) TIFFs are supported"

        def described(photometric, samples, bits):
            plural = "" if samples == 1 else "s"
            return (
                f"unsupported TIFF: photometric interpretation {photometric}, "
                f"{samples} sample{plural} per pixel (bits per sample {bits}), "
                f"image shape (32, 48); {only}"
            )

        u8 = lambda *extra: (rng.random((*shape, *extra)) * 255).astype(np.uint8)
        kinds = {
            "rgb8": (u8(3), dict(photometric="rgb"), described("RGB", 3, [8, 8, 8])),
            "rgb16": (
                (rng.random((*shape, 3)) * 999).astype(np.uint16),
                dict(photometric="rgb"),
                described("RGB", 3, [16, 16, 16]),
            ),
            "rgbf32": (
                rng.random((*shape, 3)).astype(np.float32),
                dict(photometric="rgb"),
                described("RGB", 3, [32, 32, 32]),
            ),
            "rgba8": (
                u8(4),
                dict(photometric="rgb", extrasamples=["unassalpha"]),
                described("RGB", 4, [8, 8, 8, 8]),
            ),
            "cmyk8": (u8(4), dict(photometric="separated"), described("CMYK", 4, [8, 8, 8, 8])),
            "multipage rgb8": (
                np.stack([u8(3), u8(3)]),
                dict(photometric="rgb"),
                described("RGB", 3, [8, 8, 8]),
            ),
            "gray + 2 extra samples": (
                np.ones((*shape, 3), np.uint16),
                dict(photometric="minisblack", extrasamples=["unspecified"] * 2),
                described("BlackIsZero", 3, [16, 16, 16]),
            ),
            "palette": (
                np.ones(shape, np.uint8),
                dict(photometric="palette", colormap=np.zeros((3, 256), np.uint16)),
                described("RGBPalette", 1, [8]),
            ),
            "3 samples, one BitsPerSample value": (
                u8(3),
                dict(raw=(1, 3)),
                described("BlackIsZero", 3, [8]),
            ),
            "gray+alpha": (
                np.ones((*shape, 2), np.uint16),
                dict(photometric="minisblack", extrasamples=["unassalpha"]),
                f"unsupported TIFF: 2 samples per pixel; {only}",
            ),
            "rgb + 2 extra samples": (
                u8(5),
                dict(photometric="rgb", extrasamples=["unspecified"] * 2),
                f"unsupported TIFF: 5 samples per pixel; {only}",
            ),
        }
        with tempfile.TemporaryDirectory() as directory:
            gray = write_tiff(directory, np.ones(shape))
            files = {}
            for name, (data, kw, _) in kinds.items():
                files[name] = str(Path(directory) / f"{name}.tif")
                if "raw" in kw:
                    write_raw_tiff(files[name], data, *kw["raw"])
                else:
                    tifffile.imwrite(files[name], data, **kw)
            for mode in ("fixed", "dynamic"):
                for mask_shape in (None, shape, (32, 32)):
                    ai = integrator(mask_mode=mode)
                    if mask_shape is not None:
                        ai.set_mask(np.zeros(mask_shape, np.uint8))
                    gray_error = (
                        "image shape (32, 48) does not match mask shape (32, 32)"
                        if mask_shape == (32, 32)
                        else None
                    )
                    calls = {
                        "batch1d": lambda paths: ai.batch1d(paths, 10),
                        "batch1d errors": lambda paths: ai.batch1d(paths, 10, errors=True),
                        "batch2d": lambda paths: ai.batch2d(paths, 10, 8),
                        "batch1d_iter": lambda paths: list(ai.batch1d_iter(paths, 10)),
                        "batch1d_iter std": lambda paths: list(
                            ai.batch1d_iter(paths, 10, azimuthal_std=True)
                        ),
                        "batch2d_iter": lambda paths: list(ai.batch2d_iter(iter(paths), 10, 8)),
                    }
                    for name, (_, _, message) in kinds.items():
                        for call_name, call in calls.items():
                            with self.subTest(mode=mode, mask=mask_shape, call=call_name, tiff=name):
                                results = call([files[name], gray])
                                self.assertEqual(
                                    [r.error for r in results], [message, gray_error]
                                )
                        single = {
                            "integrate1d": lambda: ai.integrate1d(files[name], 10),
                            "integrate1d std": lambda: ai.integrate1d(
                                files[name], 10, azimuthal_std=True
                            ),
                            "integrate2d": lambda: ai.integrate2d(files[name], 10, 8),
                        }
                        for call_name, call in single.items():
                            with self.subTest(mode=mode, mask=mask_shape, call=call_name, tiff=name):
                                with self.assertRaises(ValueError) as caught:
                                    call()
                                self.assertEqual(
                                    str(caught.exception), f"Failed to load TIFF: {message}"
                                )
            multi = dioptrin.MultiIntegrator(
                [integrator(radial_range=(0.0, 0.1)), integrator(radial_range=(0.0, 0.1))]
            )
            for name, (_, _, message) in kinds.items():
                with self.subTest(call="MultiIntegrator", tiff=name):
                    detector = f"detector 1: failed to load TIFF: {message}"
                    for call in (
                        lambda: multi.integrate1d([gray, files[name]], 10),
                        lambda: multi.integrate2d([gray, files[name]], 10, 8),
                    ):
                        with self.assertRaises(ValueError) as caught:
                            call()
                        self.assertEqual(str(caught.exception), detector)
                    with self.assertRaises(ValueError) as caught:
                        multi.batch1d([[gray, gray], [gray, files[name]]], 10)
                    self.assertEqual(str(caught.exception), f"frame set 1, {detector}")
                with self.subTest(call="set_mask", tiff=name):
                    # Used to raise PanicException for RGB, RGBA and CMYK.
                    ai = integrator()
                    with self.assertRaises(ValueError) as caught:
                        ai.set_mask(files[name])
                    self.assertEqual(str(caught.exception), f"Failed to load mask TIFF: {message}")

    def test_multi_integrator_per_detector(self):
        masked = integrator(radial_range=(0.0, 0.1))
        masked.set_mask(np.zeros((32, 32), np.uint8))
        multi = dioptrin.MultiIntegrator([integrator(radial_range=(0.0, 0.1)), masked])
        message = r"detector 1 image shape \(64, 96\) does not match mask shape \(32, 32\)"
        with self.assertRaisesRegex(ValueError, message):
            multi.integrate1d([GOOD, GOOD], 10)
        with self.assertRaisesRegex(ValueError, "frame set 0, " + message):
            multi.batch1d([[GOOD, GOOD]], 10)
        with self.assertRaisesRegex(ValueError, message):
            multi.integrate2d([GOOD, GOOD], 10, 8)


class SinglePathTests(unittest.TestCase):
    """Issue 40: a single path where a list is expected raises TypeError
    instead of being iterated character by character."""

    def test_every_batch_method_rejects_a_single_path(self):
        ai = integrator()
        multi = dioptrin.MultiIntegrator(
            [integrator(radial_range=(0.0, 0.1)), integrator(radial_range=(0.0, 0.1))]
        )
        with tempfile.TemporaryDirectory() as directory:
            path = write_tiff(directory, IMAGE)
            singles = {
                "str": (path, r"not a single str$"),
                "bytes": (path.encode(), r"not a single bytes \(file paths must be str"),
                "Path": (Path(path), r"not a single \w*Path \(file paths must be str"),
                "bytearray": (bytearray(path.encode()), r"not a single bytearray \(file paths must be str"),
            }
            for kind, (single, suffix) in singles.items():
                calls = {
                    "batch1d": (lambda: ai.batch1d(single, 10), "images must be a list of file paths"),
                    "batch2d": (lambda: ai.batch2d(single, 10, 8), "tiff_paths must be a list of file paths"),
                    "batch1d_iter": (lambda: ai.batch1d_iter(single, 10), "images must be a list or iterable"),
                    "batch2d_iter": (lambda: ai.batch2d_iter(single, 10, 8), "images must be a list or iterable"),
                    "multi.batch1d": (lambda: multi.batch1d(single, 10), "images must be a list of frame sets"),
                    "multi.batch1d frame set": (
                        lambda: multi.batch1d([single], 10),
                        r"images\[0\] must be a list with one image per detector",
                    ),
                    "multi.integrate1d": (
                        lambda: multi.integrate1d(single, 10),
                        "images must be a list with one image per detector",
                    ),
                    "multi.integrate2d": (
                        lambda: multi.integrate2d(single, 10, 8),
                        "images must be a list with one image per detector",
                    ),
                }
                for name, (call, prefix) in calls.items():
                    with self.subTest(kind=kind, call=name):
                        with self.assertRaisesRegex(TypeError, f"^{prefix}.*{suffix}"):
                            call()

            # Other bad arguments still name the argument in a note, as
            # PyO3 does for typed parameters (unchanged from main).
            # The list arguments are still converted first, so a second bad
            # argument does not change which error is raised.
            prefixed = {
                "batch1d": (lambda: ai.batch1d(5, 10), "images"),
                "batch2d": (lambda: ai.batch2d([Path(path)], 10, 8), "tiff_paths"),
                "multi.batch1d": (lambda: multi.batch1d(5, 10), "images"),
                "multi.batch1d frame set": (lambda: multi.batch1d([[5, 5]], 10), "images"),
                "multi.integrate1d": (lambda: multi.integrate1d(5, 10), "images"),
                "multi.integrate2d": (lambda: multi.integrate2d(5, 10, 8), "images"),
                "batch1d, bad n_points": (lambda: ai.batch1d(5, -1), "images"),
                "batch1d str, bad n_points": (lambda: ai.batch1d(path, -1), "images"),
                "batch1d, bad num_workers": (
                    lambda: ai.batch1d(5, 10, num_workers=-1),
                    "images",
                ),
                "batch2d, bad n_radial": (lambda: ai.batch2d(5, -1, 8), "tiff_paths"),
                "batch2d str, bad n_azimuthal": (lambda: ai.batch2d(path, 10, -1), "tiff_paths"),
                "multi.integrate1d, bad n_points": (lambda: multi.integrate1d(5, -1), "images"),
                "multi.batch1d, bad n_points": (lambda: multi.batch1d(5, -1), "images"),
            }
            for name, (call, argument) in prefixed.items():
                with self.subTest(call=name):
                    with self.assertRaises(TypeError) as caught:
                        call()
                    self.assertEqual(
                        getattr(caught.exception, "__notes__", None),
                        [f"while processing '{argument}'"],
                    )

            # A path is recognised by its type, as os.fspath does: an
            # iterable whose instance __getattr__ raises, or answers any
            # name, is still streamed item by item.
            class Raising:
                def __init__(self, items):
                    self.items = items

                def __iter__(self):
                    return iter(self.items)

                def __getattr__(self, name):
                    raise KeyError(name)

            class Proxy(Raising):
                def __getattr__(self, name):
                    return lambda *args: None

            for wrapper in (Raising, Proxy):
                with self.subTest(iterable=wrapper.__name__):
                    results = list(ai.batch1d_iter(wrapper([path, path]), 10))
                    self.assertEqual([r.error for r in results], [None, None])
                    results = list(ai.batch2d_iter(wrapper([IMAGE]), 10, 8))
                    self.assertEqual([r.error for r in results], [None])

            # A one-item list still works everywhere.
            self.assertTrue(ai.batch1d([path], 10)[0].is_ok())
            self.assertTrue(ai.batch2d([path], 10, 8)[0].is_ok())
            self.assertTrue(next(ai.batch1d_iter([path], 10)).is_ok())
            self.assertTrue(next(ai.batch2d_iter((p for p in [path]), 10, 8)).is_ok())
            self.assertEqual(len(multi.batch1d([[path, path]], 10)), 1)


class MultiIntegratorMixedInputTests(unittest.TestCase):
    """Item 3: lists mixing TIFF paths and arrays work for 1D."""

    def test_mixed_lists_match_arrays(self):
        other = np.random.default_rng(1).random((40, 50)) * 50
        multi = dioptrin.MultiIntegrator([integrator(radial_range=(0.0, 0.1)),
                                          integrator(radial_range=(0.0, 0.1))])
        with tempfile.TemporaryDirectory() as directory:
            path = write_tiff(directory, IMAGE)
            for errors in (False, True):
                arrays = multi.integrate1d([IMAGE, other], 20, errors=errors)
                mixed = multi.integrate1d([path, other], 20, errors=errors)
                np.testing.assert_allclose(mixed.intensity, arrays.intensity)
                np.testing.assert_allclose(mixed.radial, arrays.radial)
                if errors:
                    np.testing.assert_allclose(mixed.errors, arrays.errors)
                batch = multi.batch1d([[IMAGE, other], [path, other]], 20, errors=errors)
                for result in batch:
                    np.testing.assert_allclose(result.intensity, arrays.intensity)
            paths = multi.integrate1d([path, path], 20)
            np.testing.assert_allclose(
                paths.intensity, multi.integrate1d([IMAGE, IMAGE], 20).intensity)


class SupersampledDefaultTests(unittest.TestCase):
    """Without n_ss every entry point uses 10 x 10 points per pixel."""

    def test_default_is_ten_points_per_edge(self):
        image = (np.arange(64 * 96, dtype=np.float64) % 97 + 1).reshape(64, 96)

        def pattern(integrator):
            return np.array(integrator.integrate1d(image, 200).intensity)

        ten = dioptrin.Integrator.from_poni_dict(PONI, method="supersampled", n_ss=10)
        five = dioptrin.Integrator.from_poni_dict(PONI, method="supersampled", n_ss=5)
        self.assertFalse(np.array_equal(pattern(five), pattern(ten)))
        np.testing.assert_array_equal(
            pattern(dioptrin.Integrator.from_poni_dict(PONI, method="supersampled")), pattern(ten))
        changed = dioptrin.Integrator.from_poni_dict(PONI)
        changed.set_method("supersampled")
        np.testing.assert_array_equal(pattern(changed), pattern(ten))


class ArgumentValidationTests(unittest.TestCase):
    """Item 4: arguments that core would panic on (or misuse) are rejected."""

    def test_bin_counts(self):
        ai = integrator()
        multi = dioptrin.MultiIntegrator([integrator(radial_range=(0.0, 0.1))])
        calls = {
            "n_points": [
                lambda: ai.integrate1d(GOOD, 0),
                lambda: ai.batch1d([GOOD], 0),
                lambda: ai.batch1d_iter([GOOD], 0),
                lambda: multi.integrate1d([GOOD], 0),
                lambda: multi.batch1d([[GOOD]], 0),
                lambda: ai.prepare_dynamic1d(SHAPE, 0),
            ],
            "n_radial": [
                lambda: ai.integrate2d(GOOD, 0, 8),
                lambda: ai.batch2d([], 0, 8),
                lambda: ai.batch2d_iter([GOOD], 0, 8),
                lambda: ai.batch2d_iter([GOOD], 0, 8, azimuthal_range=(0, 1)),
                lambda: multi.integrate2d([GOOD], 0, 8),
            ],
            "n_azimuthal": [
                lambda: ai.integrate2d(GOOD, 10, 0),
                lambda: ai.batch2d([], 10, 0),
                lambda: ai.batch2d_iter([GOOD], 10, 0),
                lambda: multi.integrate2d([GOOD], 10, 0),
            ],
        }
        for name, group in calls.items():
            for call in group:
                with self.subTest(name), self.assertRaisesRegex(ValueError, "must be positive"):
                    call()

    def test_q_units_need_a_wavelength(self):
        no_wavelength = {k: v for k, v in PONI.items() if k != "wavelength"}
        for unit in ("q_A^-1", "q_nm^-1"):
            with self.assertRaisesRegex(ValueError, "wavelength"):
                integrator(no_wavelength, unit=unit)
        ai = integrator(no_wavelength)
        self.assertTrue(np.all(np.isfinite(ai.integrate1d(GOOD, 10).intensity)))
        with self.assertRaisesRegex(ValueError, "wavelength"):
            ai.set_unit("q_A^-1")
        self.assertEqual(ai.get_unit(), "2th_rad")

    def test_radial_range(self):
        for bad in [(0.1, 0.0), (0.1, 0.1), (float("nan"), 0.1), (0.0, float("inf"))]:
            with self.subTest(bad), self.assertRaisesRegex(ValueError, "radial_range"):
                integrator(radial_range=bad)

    def test_histogram_method_removed_and_standalone_method_works(self):
        for method in ("histogram", "hist", "HISTOGRAM"):
            with self.subTest(method), self.assertRaisesRegex(ValueError, "Unknown integration method"):
                integrator(method=method)
        ai = integrator(method="counting", radial_range=(0.01, 0.1))
        with self.assertRaisesRegex(ValueError, "Unknown integration method"):
            ai.set_method("histogram")
        res = ai.integrate1d_histogram(GOOD, 10)
        self.assertTrue(np.any(np.asarray(res.intensity) > 0))
        res_err = ai.integrate1d_histogram(GOOD, 10, errors=True)
        self.assertIsNotNone(res_err.errors)
        self.assertEqual(len(res_err.errors), 10)

    def test_supersampling_factor(self):
        with self.assertRaisesRegex(ValueError, "n_ss must be positive"):
            integrator(method="supersampled", n_ss=0)
        ai = integrator()
        with self.assertRaisesRegex(ValueError, "n_ss must be positive"):
            ai.set_method("supersampled", n_ss=0)

    def test_polarization_factor(self):
        for bad in (1.5, -1.01, float("nan")):
            with self.subTest(bad), self.assertRaisesRegex(ValueError, "polarization_factor"):
                integrator(polarization_factor=bad)
        ai = integrator(polarization_factor=-1.0)
        with self.assertRaisesRegex(ValueError, "polarization_factor"):
            ai.set_polarization_factor(2.0)
        ai.set_polarization_factor(0.99)
        ai.set_polarization_factor(None)

    def test_empty_images(self):
        ai = integrator(method="counting")
        with self.assertRaisesRegex(ValueError, "non-empty"):
            ai.integrate1d(np.ones((0, 5)), 10)
        with self.assertRaisesRegex(ValueError, "non-empty"):
            ai.batch1d_iter([np.ones((0, 5))], 10)
        with self.assertRaisesRegex(ValueError, r"images\[1\] must be non-empty"):
            ai.batch1d_iter([GOOD, np.ones((0, 5)), "x.tif"], 10)


if __name__ == "__main__":
    unittest.main()
