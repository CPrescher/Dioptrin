#!/usr/bin/env python3
"""Generate an artificial Eiger2 9M map of a laser-heated diamond anvil cell.

The file has the layout of a scan written at a synchrotron beamline: 625 frames (25 x 25
points) of 3262 x 3108 pixels, 32-bit counts, one Bitshuffle/LZ4 chunk per frame. Nothing in
it was measured. Lattice parameters, intensities and the map are illustrative, not reference
data. The frames depend only on the seed and the NumPy version.

    python generate_dac_map.py OUTPUT_DIRECTORY [--side 25] [--workers 8]

writes dac_map.h5, dac_map.poni and dac_map_mask.npy (True = invalid pixel).
Needs numpy, h5py and hdf5plugin.
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

# A Bitshuffle plugin built for another HDF5 library makes h5py fail; use the one of hdf5plugin.
os.environ["HDF5_PLUGIN_PATH"] = os.devnull
import h5py
import hdf5plugin
import numpy as np

SHAPE = (3262, 3108)
PIXEL = 75e-6
DATASET = "entry_0000/instrument/eiger/data"
INVALID = np.uint32(2**32 - 1)
SEED = 20270101
# Horizontal and vertical gaps between the modules and sensors of an Eiger2 CdTe 9M.
GAP_ROWS = [(0, 2), (506, 552), (1054, 1102), (1608, 1652), (2159, 2201), (2710, 2751), (3261, 3262)]
GAP_COLS = [(510, 516), (1024, 1042), (1551, 1556), (2064, 2082), (2590, 2597), (3104, 3108)]
# Geometry in the PONI convention; orientation 2 means that row 0 is at the top.
DIST, PONI1, PONI2, ROT1, ROT2, WAVELENGTH = 0.185, 0.118, 0.114, 0.010, 0.012, 0.3738e-10
STEP = 0.002  # degrees, grid of the one-dimensional model
GRID = np.arange(0, 60, STEP)


def reflections(kind, a, c=None):
    """(2theta in degrees, relative intensity) of simple structures."""
    lines = {}
    for h in range(0, 8):
        for k in range(-7, 8):
            for l in range(-7, 8):
                if (h, k, l) == (0, 0, 0):
                    continue
                if kind == "hcp":
                    inv2 = 4 / 3 * (h * h + h * k + k * k) / a**2 + l * l / c**2
                    f2 = 4 * np.cos(np.pi * ((h + 2 * k) / 3 + l / 2)) ** 2
                else:
                    if len({h % 2, k % 2, l % 2}) != 1:
                        continue
                    inv2 = (h * h + k * k + l * l) / a**2
                    f2 = 16.0
                    if kind == "rocksalt":  # Mg 12, O 8 electrons
                        f2 *= ((12 + 8) if h % 2 == 0 else (12 - 8)) ** 2 / 400
                s = WAVELENGTH * 1e10 * np.sqrt(inv2) / 2
                if s > 0.45 or f2 < 1e-6:
                    continue
                weight = f2 * (1 if h == 0 else 2) * np.exp(-0.45 * inv2)
                lines[round(s, 6)] = lines.get(round(s, 6), 0) + weight
    s = np.array(sorted(lines))
    theta = np.arcsin(s)
    i = np.array([lines[v] for v in s]) / (np.sin(theta) ** 2 * np.cos(theta))
    return np.degrees(2 * theta), i / i.max()


def profile(lines, fwhm):
    out = np.zeros_like(GRID)
    for centre, height in zip(*lines):
        lo, hi = np.searchsorted(GRID, (centre - 12 * fwhm, centre + 12 * fwhm))
        x = (GRID[lo:hi] - centre) / (fwhm / 2)
        out[lo:hi] += height * (0.3 / (1 + x * x) + 0.7 * np.exp(-np.log(2) * x * x))
    return out


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def map_point(index, side):
    """Amount of each phase and the strain at one map point; coordinates run from -1 to 1."""
    row, col = divmod(index, side)
    y, x = (2 * np.array([row, col]) / (side - 1) - 1) if side > 1 else (0.0, 0.0)
    r, phi = np.hypot(x, y), np.arctan2(y, x)
    chamber = sigmoid((0.88 + 0.03 * np.cos(3 * phi) - r) / 0.03)
    sample = sigmoid((0.50 + 0.07 * np.cos(2 * phi + 0.6) + 0.05 * np.sin(5 * phi) - r) / 0.035)
    hot = np.exp(-((x - 0.10) ** 2 + (y + 0.06) ** 2) / (2 * 0.20**2))  # laser spot
    fcc = sigmoid((hot - 0.5) / 0.07)
    return {
        "hcp-Fe": sample * (1 - fcc),
        "fcc-Fe": sample * fcc,
        "MgO": chamber * sigmoid((0.68 - r) / 0.04) * (1 - 0.75 * sample),
        "Ne": chamber * (1 - 0.5 * sample),
        "Re": 1 - chamber,
        "strain": 0.004 * r**2 - 0.006,  # the pressure is highest in the centre
        "hot": hot * sample,
    }


class Detector:
    def __init__(self):
        rows = (SHAPE[0] - 1 - np.arange(SHAPE[0]) + 0.5) * PIXEL - PONI1
        cols = (np.arange(SHAPE[1]) + 0.5) * PIXEL - PONI2
        t1, t2 = np.meshgrid(rows, cols, indexing="ij", sparse=True)
        c1, s1, c2, s2 = np.cos(ROT1), np.sin(ROT1), np.cos(ROT2), np.sin(ROT2)
        v2, z = t2 * c1 + DIST * s1, DIST * c1 - t2 * s1
        v1, z = t1 * c2 - z * s2, t1 * s2 + z * c2
        self.tth = np.degrees(np.arctan2(np.hypot(v1, v2), z)).astype(np.float32)
        chi = np.arctan2(v1, v2)
        self.bin = (self.tth / STEP + 0.5).astype(np.int32)
        # The opening of the cell is an ellipse; the seat absorbs what lies outside it.
        edge = 31.5 + 2.0 * np.cos(2 * (chi - 0.3))
        self.shadow = (0.45 + 0.55 * sigmoid((edge - self.tth) / 0.5)).astype(np.float32)
        arm = (np.abs(v1) < 1.0e-3) & (v2 < 0)
        self.shadow *= np.where((self.tth < 1.4) | (arm & (self.tth < 6)), 0.15, 1).astype(np.float32)
        self.texture = (1 + 0.55 * np.cos(2 * chi) + 0.25 * np.cos(6 * chi)).astype(np.float32)
        rng = np.random.default_rng(SEED)
        mask = np.zeros(SHAPE, bool)
        for a, b in GAP_ROWS:
            mask[a:b] = True
        for a, b in GAP_COLS:
            mask[:, a:b] = True
        mask[rng.integers(0, SHAPE[0], 15000), rng.integers(0, SHAPE[1], 15000)] = True  # dead pixels
        self.mask = mask
        # Reflections of the two diamond anvils: fixed positions, intensity varies over the map.
        a = 3.567
        d = np.array([a / np.sqrt(n) for n in (3, 8, 11, 16, 19, 24, 27)])
        rings = np.degrees(2 * np.arcsin(WAVELENGTH * 1e10 / 2 / d))
        self.diamond = [(rng.choice(rings), rng.uniform(-np.pi, np.pi), 10 ** rng.uniform(2.8, 5.2)) for _ in range(26)]

    def locate(self, tth, chi):
        """Pixel whose direction is (tth, chi), from the inverse of the rotations."""
        t = np.radians(tth)
        v1, v2, z = np.sin(t) * np.sin(chi), np.sin(t) * np.cos(chi), np.cos(t)
        t1, z = v1 * np.cos(ROT2) + z * np.sin(ROT2), z * np.cos(ROT2) - v1 * np.sin(ROT2)
        t2, z = v2 * np.cos(ROT1) - z * np.sin(ROT1), v2 * np.sin(ROT1) + z * np.cos(ROT1)
        return SHAPE[0] - 0.5 - (t1 * DIST / z + PONI1) / PIXEL, (t2 * DIST / z + PONI2) / PIXEL - 0.5

    def spot(self, image, tth, chi, height, width):
        y, x = self.locate(tth, chi)
        n = int(6 * width) + 2
        j, i = int(round(y)), int(round(x))
        if not (n < j < SHAPE[0] - n and n < i < SHAPE[1] - n):
            return
        g = np.exp(-((np.arange(j - n, j + n + 1) - y) ** 2) / (2 * width**2))
        h = np.exp(-((np.arange(i - n, i + n + 1) - x) ** 2) / (2 * width**2))
        image[j - n : j + n + 1, i - n : i + n + 1] += height * np.outer(g, h)


def frame(det, index, side):
    rng = np.random.default_rng([SEED, index])
    p = map_point(index, side)
    e = 1 + p["strain"]
    warm = 1 + 0.012 * p["hot"]
    fcc_iron = reflections("fcc", 3.47 * e * warm)
    # Compton scattering of the diamonds: a broad hump on a flat level.
    smooth = 104 + 93 * np.exp(-(((GRID - 14.5) / 8.5) ** 2)) + 60 * np.exp(-((GRID / 1.2) ** 2))
    smooth += p["hcp-Fe"] * 330 * profile(reflections("hcp", 2.40 * e * warm, 3.84 * e * warm), 0.11)
    smooth += p["fcc-Fe"] * 130 * profile(fcc_iron, 0.08)
    smooth += p["MgO"] * 170 * profile(reflections("rocksalt", 3.97 * e), 0.12)
    smooth += p["Ne"] * 110 * profile(reflections("fcc", 3.22 * e), 0.09)
    image = smooth.astype(np.float32)[det.bin]
    if p["Re"] > 1e-3:
        rhenium = p["Re"] * 420 * profile(reflections("hcp", 2.66, 4.29), 0.16)
        image += rhenium.astype(np.float32)[det.bin] * det.texture
    image *= det.shadow
    # Recrystallized grains in the hot spot give a spotty pattern.
    for _ in range(rng.poisson(260 * p["fcc-Fe"])):
        k = rng.choice(len(fcc_iron[0]), p=fcc_iron[1] / fcc_iron[1].sum())
        det.spot(image, fcc_iron[0][k] + rng.normal(0, 0.015), rng.uniform(-np.pi, np.pi), 10 ** rng.uniform(1.8, 3.6), 1.6)
    for tth, chi, height in det.diamond:
        det.spot(image, tth, chi, height * rng.uniform(0.2, 1), 2.5)
    counts = rng.poisson(image).astype(np.uint32)
    counts[det.mask] = INVALID
    return counts


_detector = None


def compressed(task):
    global _detector
    if _detector is None:
        _detector = Detector()
    index, side = task
    counts = frame(_detector, index, side)
    with h5py.File(f"{index}.h5", "w", driver="core", backing_store=False) as f:
        d = f.create_dataset("d", data=counts[None], chunks=(1, *SHAPE), **hdf5plugin.Bitshuffle(nelems=0, cname="lz4"))
        return index, d.id.read_direct_chunk((0, 0, 0))[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", type=Path)
    parser.add_argument("--side", type=int, default=25, help="map points per side")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "dac_map.poni").write_text(
        "# Artificial geometry of generate_dac_map.py\nponi_version: 2.1\nDetector: Eiger2CdTe_9M\n"
        'Detector_config: {"orientation": 2}\n'
        f"Distance: {DIST}\nPoni1: {PONI1}\nPoni2: {PONI2}\nRot1: {ROT1}\nRot2: {ROT2}\nRot3: 0.0\nWavelength: {WAVELENGTH}\n"
    )
    np.save(args.output / "dac_map_mask.npy", Detector().mask)
    n = args.side**2
    with h5py.File(args.output / "dac_map.h5", "w") as f, ProcessPoolExecutor(args.workers) as pool:
        d = f.create_dataset(DATASET, (n, *SHAPE), np.uint32, chunks=(1, *SHAPE), **hdf5plugin.Bitshuffle(nelems=0, cname="lz4"))
        f["entry_0000/title"] = "Artificial map of a laser-heated diamond anvil cell; not measured"
        f["entry_0000"].attrs.update(seed=SEED, map_shape=(args.side, args.side), numpy=np.__version__)
        size = 0
        for index, chunk in pool.map(compressed, [(i, args.side) for i in range(n)]):
            d.id.write_direct_chunk((index, 0, 0), chunk)
            size += len(chunk)
    print(f"{n} frames, {size / 1e9:.3f} GB compressed, {size / n / 1e6:.3f} MB per frame")


if __name__ == "__main__":
    main()
