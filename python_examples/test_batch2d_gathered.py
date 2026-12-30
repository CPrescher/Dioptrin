"""batch2d and batch2d_stack on enough large frames to use gathered strips
must equal integrate2d bit for bit, whatever the input type and options."""

import os
import tempfile

import numpy as np

import dioptrin

SHAPE = (1024, 530)  # at least 1 MiB per frame also as uint16
N_FRAMES = 35  # eight groups of four plus a tail
PONI = """Detector: Detector
Detector_config: {"pixel1": 1e-4, "pixel2": 1e-4}
poni_version: 2
Distance: 0.1
Poni1: 0.05
Poni2: 0.03
Rot1: 0.01
Rot2: 0.0
Rot3: 0.0
Wavelength: 4e-11
"""


def bits(a):
    return np.ascontiguousarray(a).tobytes()


def main():
    rng = np.random.default_rng(0)
    counts = rng.poisson(50, (N_FRAMES, *SHAPE))
    mask = (rng.random(SHAPE) < 0.03).astype(np.uint8)
    with tempfile.TemporaryDirectory() as folder:
        poni = os.path.join(folder, "test.poni")
        with open(poni, "w") as f:
            f.write(PONI)
        for dtype in ("float64", "float32", "uint16", "uint32", "int32"):
            stack = counts.astype(dtype)
            frames = list(stack)
            for fast in (True, False):
                for errors in (False, True):
                    for span in (None, (-1.0, 2.0)):
                        args = dict(errors=errors, azimuthal_range=span)
                        ai = dioptrin.Integrator(
                            poni, method="pixel_split", unit="2th_deg", fast_math=fast
                        )
                        ai.set_mask(mask)
                        want = [ai.integrate2d(f, 200, 36, **args) for f in frames]
                        got = [r.result for r in ai.batch2d(frames, 200, 36, **args)]
                        stacked = ai.batch2d_stack(stack, 200, 36, **args)
                        y, e = stacked if errors else (stacked, None)
                        case = (dtype, fast, errors, span)
                        for i, w in enumerate(want):
                            assert bits(got[i].intensity_array) == bits(w.intensity_array), case
                            assert bits(y[i]) == bits(w.intensity_array), case
                            if errors:
                                assert bits(got[i].errors_array) == bits(w.errors_array), case
                                assert bits(e[i]) == bits(w.errors_array), case
    print("gathered batch2d equals integrate2d")


if __name__ == "__main__":
    main()
