# Detector file to patterns

The benchmark of reading, decoding and integrating a complete compressed scan uses an
artificial map, so that it can be repeated without measured data.

```bash
python generate_dac_map.py map   # numpy, h5py, hdf5plugin; about half a minute on eight cores
python prepare.py map            # checksums of all frames and masks
```

`generate_dac_map.py` writes 625 frames (25 × 25 points) of an Eiger2 9M detector: 32-bit
counts, one Bitshuffle/LZ4 chunk per frame, 5.6 GB. It models a laser-heated diamond anvil
cell with hcp and fcc iron, MgO, neon and a rhenium gasket, on the Compton background of the
diamonds. All parameters are illustrative. The result depends on the seed and the version of
NumPy; on another type of processor single counts can differ.

With NumPy 2.6.0, h5py 3.14.0 and hdf5plugin 7.1.0 on an Apple M4 Pro the SHA-256 of `dac_map.h5` is
`8dfc332245e9c19ae61d0d7670b251bf948eb90596a7a3781465eb7c383db646`.

The timing programs are `benchmarks/fused-eiger` of dioptrin-io 0.4.5 (arguments: file, PONI,
`mask.u8`, `ref.json`, output, passes) and
`docs/benchmarks/2026-11-05-full-file-mask-modes/bench_full_file.py` for the Python paths.
`maxwell-scan-file.sbatch` runs the first one on a node of the Maxwell cluster at DESY.
