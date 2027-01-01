#!/usr/bin/env python3
"""Checksums and masks that the file benchmarks need for a map of generate_dac_map.py.

    python prepare.py DIRECTORY

writes ref.json (SHA-256 of the counts of every frame, decoded with h5py independently of
dioptrin-io), mask.u8 (one byte per pixel, row 0 at the bottom as Dioptrin expects) and, if
FabIO is installed, mask.tif. Needs numpy, h5py and hdf5plugin.
"""
import hashlib
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ["HDF5_PLUGIN_PATH"] = os.devnull  # see generate_dac_map.py
import h5py
import hdf5plugin  # noqa: F401, registers the filter
import numpy as np

DATASET = "entry_0000/instrument/eiger/data"


def digests(task):
    path, start, stop = task
    with h5py.File(path) as f:
        d = f[DATASET]
        return [hashlib.sha256(d[i].astype("<u4", copy=False).tobytes()).hexdigest() for i in range(start, stop)]


def main():
    folder = Path(sys.argv[1])
    path = folder / "dac_map.h5"
    mask = np.ascontiguousarray(np.load(folder / "dac_map_mask.npy")[::-1]).astype(np.uint8)
    mask.tofile(folder / "mask.u8")
    try:
        import fabio.tifimage

        fabio.tifimage.TifImage(data=mask).write(str(folder / "mask.tif"))
    except ImportError:
        pass
    with h5py.File(path) as f:
        n = len(f[DATASET])
    with ProcessPoolExecutor(8) as pool:
        parts = pool.map(digests, [(path, i, min(i + 20, n)) for i in range(0, n, 20)])
        frames = [h for part in parts for h in part]
    (folder / "ref.json").write_text(json.dumps({"frame_sha256": frames}))
    print(f"{n} frames, {len(set(frames))} different, {int(mask.sum())} masked pixels")


if __name__ == "__main__":
    main()
