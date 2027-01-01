# Paper benchmark rerun (2026-12-30, Dioptrin 0.22.0)

Protocol for rerunning the paper comparison of Dioptrin, pyFAI and azint with
Dioptrin 0.22.0 and the newest azint and pyFAI. It replaces the
[0.16.0 rerun](../2026-11-25-paper-0.16.0/README.md) as the source of the
paper's numbers. The run scripts are in
[`benchmarks/comparison/paper-0.22.0/`](../../../benchmarks/comparison/paper-0.22.0/):

| Computer | Script | Start |
| --- | --- | --- |
| MacBook (M4 Pro, Metal) | `run-macos.sh` | `bash benchmarks/comparison/paper-0.22.0/run-macos.sh` |
| Windows (9800X3D, RTX 5070 Ti), not used for the paper | `run-windows.ps1` | `powershell -ExecutionPolicy Bypass -File benchmarks\comparison\paper-0.22.0\run-windows.ps1` |
| Maxwell (EPYC 9475F, H200 NVL) | `submit-maxwell.sh` | `bash benchmarks/comparison/paper-0.22.0/submit-maxwell.sh all` |

All three accept a dry run (`--dry-run`, `-DryRun`) that prints the command
lines, and a quick installation check (`--quick`, `-Quick`, `quick`). The date
in the result names is the protocol date, not the day a pass ran.

## Versions

| Library | 0.16.0 rerun | Now |
| --- | --- | --- |
| Dioptrin | 0.16.0 | 0.22.0 |
| azint | `4f78cc3b` (1.2.6.dev6) | `c634de11` (upstream master, 10 December 2026) |
| pyFAI | 2026.9.0 | 2026.9.0, still the newest release |
| Rust compiler | latest stable at build time | 1.101.0, pinned |

All three computers must run the same commit of this repository.
`environment.json` in each result directory records it, and `compare.py`
refuses an installed Dioptrin that does not match the source tree.

**Rust.** `setup.py` builds Dioptrin with this release on all three computers,
whatever their default toolchain is, and stops if another version answers.
rustup downloads it if it is missing. To install it beforehand, run
`rustup toolchain install 1.101.0`. Leave `RUST_TOOLCHAIN` unset on Maxwell. The
version is recorded as `rustc` in the build record.

**Dioptrin.** 0.20.5 changed the CPU batch kernels and table building, the
Metal kernels and the CUDA kernels. The later versions up to 0.21.1 mostly
restructured that code. 0.22.0 changed one timed path: CPU 2D batches of large
frames copy the pixels of four frames together for one section of the table at a
time. The results are identical.

**azint.** The one change to the timed code is that `integrate` no longer clips
the variance at zero before the square root, which affects rows with
uncertainties. The 2D sigma is still divided by the normalisation twice, so it
stays not comparable with the other libraries.

**pyFAI.** The uninitialised scratch buffer in the full-splitting 2D code is
still in the released version. Maxwell needs the patched wheel again.

## What changed in the passes

**Frame series.** The `frames` workload of the generated 4M and 9M images now
uses 32 distinct images instead of 4 (generator version 2 in `datasets.json`).
With 4 images in a call of 32 frames, part of the input was reused from the CPU
cache. The first four images are unchanged, so the `repeated` and Pilatus cases
stay the same. `frames` cases are not comparable with earlier runs. The Windows
SMT passes (`--frames 64`) go through the 32 images twice. While a pass runs, the
images take 1.1 GB (4M) and 2.4 GB (9M) in its result directory, and 2D
passes also keep 32 reference cakes per one-worker case.

Bins, cakes, subpixels, workers, trials, call paths and GPU precision
are otherwise those of the [0.16.0 rerun](../2026-11-25-paper-0.16.0/README.md#what-changed-against-the-24-november-runs).
Two computers differ:

- **Mac:** GPU (Metal, and pyFAI with OpenCL), and the CPU at 1 and 8 workers
  for all three libraries. This leaves out the CPU scaling and call-path rows of
  the earlier Mac runs, which Maxwell measures, and stock `pyfai-full` in 2D on
  the CPU (the pyFAI bug above).
- **Maxwell:** stock `pyfai-full-opencl` is left out of the primary 2D jobs.
  All 17 failures of those jobs in the 0.16.0 rerun were this variant. The
  patched job measures it. The float32 2D job (1 trial) keeps the stock variant.

## Before starting, on every computer

1. Get the commit and check that the tree is clean:

   ```bash
   git fetch origin
   git switch <branch with these scripts>   # or main, once merged
   git pull
   git status --short                        # must print nothing
   ```

2. `Cargo.lock` is not tracked, and one left over from an earlier version stops
   the build with "cannot update the lock file ... because --locked was passed".
   Move it away; the build then writes a new one and keeps a copy in the build
   record:

   ```bash
   mv Cargo.lock Cargo.lock.old
   ```

   Keep the new file until all passes on that computer are done.

3. Rebuild the benchmark environment (machine sections below). This is required
   even if one exists: both Dioptrin and azint changed. Do not pass
   `--allow-unverified-build` or `--allow-list-conversion` for paper runs.
4. Run the quick check and read its result.
5. Close other programs, including other coding sessions and browsers, keep the
   computer from sleeping, and leave it alone while it runs.

### Reading the quick check

In `benchmark-results/2026-12-30-<machine>-quick/`:

- `skipped.json` must not list a GPU variant. A missing CUDA, Metal or OpenCL
  device does not fail the run; it only appears here.
- `failures.json` may only list 2D rows of stock `pyfai-full`,
  `pyfai-full-omp` or `pyfai-full-opencl` (the pyFAI bug above). Any other
  failure is an installation problem. With failures the script or job reports
  exit status 1.

### Restarting

A pass whose result directory exists is skipped. After an interruption, rename
or delete the directory of the unfinished pass and start the script again.

## MacBook (M4 Pro + Metal)

```bash
brew install gcc   # once; azint needs it for OpenMP
python3 benchmarks/comparison/setup.py --with-metal --with-opencl --azint-fast-math
bash benchmarks/comparison/paper-0.22.0/run-macos.sh --quick
caffeinate -i bash benchmarks/comparison/paper-0.22.0/run-macos.sh
```

| # | Result directory | Contents | Duration (0.21.1 run) |
| --- | --- | --- | --- |
| 1 | `2026-12-30-macos-gpu-f64` | float64, 1D and 2D, Metal and OpenCL; 3 trials of 3 x 1 s | 0.6 h |
| 2 | `2026-12-30-macos-cpu-reference` | Dioptrin CPU at 1 and 8 workers, 1D and 2D; 3 trials of 3 x 1 s | 0.5 h |
| 3 | `2026-12-30-macos-gpu-f32` | float32 inputs, 1D and 2D, Metal and OpenCL; 1 trial | 0.1 h |
| 4 | `2026-12-30-macos-cpu-libraries-1d` | azint and pyFAI, CPU at 1 and 8 workers, 1D; 3 trials of 3 x 1 s | 0.6 h |
| 5 | `2026-12-30-macos-cpu-libraries-2d` | the same in 2D, without `pyfai-full` | 1.1 h |

The script does not include 2D `pyfai-full`. It needs a pyFAI wheel with the
one-line fix described in the
[0.16.0 rerun](../2026-11-25-paper-0.16.0/README.md#maxwell-epyc-9475f--h200-nvl),
in its own environment:

```bash
python3 benchmarks/comparison/setup.py --venv .venv-benchmark-pyfai-patched \
    --with-metal --with-opencl --azint-fast-math --pyfai-wheel /path/to/patched.whl
caffeinate -i .venv-benchmark-pyfai-patched/bin/python benchmarks/comparison/compare.py \
    --output benchmark-results/2026-12-30-macos-cpu-pyfai-patched-2d \
    --dimensions 2d --workers 8 --trials 3 --seconds 1.0 --variants pyfai-full
```

Stock `pyfai-full-opencl` can fail single 2D cases in the first pass (the pyFAI
bug above).

## Windows workstation (RTX 5070 Ti)

Build in a Visual Studio Developer PowerShell; the runs do not need one:

```powershell
python benchmarks/comparison/setup.py --with-cuda --with-opencl
powershell -ExecutionPolicy Bypass -File benchmarks\comparison\paper-0.22.0\run-windows.ps1 -Quick
powershell -ExecutionPolicy Bypass -File benchmarks\comparison\paper-0.22.0\run-windows.ps1
```

| # | Result directory | Contents | Duration (0.16.0 rerun) |
| --- | --- | --- | --- |
| 1 | `2026-12-30-windows-ablation-paths` | Dioptrin CPU only, call paths; 1 trial | 0.8 h |
| 2 | `2026-12-30-windows-f64-1d` | primary float64 1D; 3 trials of 3 x 1 s | 3 h |
| 3 | `2026-12-30-windows-f64-2d` | primary float64 2D; 3 trials of 3 x 1 s | 10 h |
| 4 | `2026-12-30-windows-f64-1d-smt` | CPU, 1, 12 and 16 workers, `--frames 64`; 1 trial | 0.8 h |
| 5 | `2026-12-30-windows-f64-2d-smt` | the same in 2D | 1.5 h |
| 6 | `2026-12-30-windows-f32-1d` | float32 inputs, 1D; 1 trial | 0.7 h |
| 7 | `2026-12-30-windows-f32-2d` | float32 inputs, 2D; 1 trial | 2.5 h |
| 8 | `2026-12-30-windows-cuda-f64` | CUDA with `--gpu-precision f64`; 1 trial | 0.1 h |

Pass 3 can exit with status 1 because of stock `pyfai-full-opencl` (3 of 1740
cases last time). Keep `failures.json` as it is. If single cases are repeated
with `compare.py --case <case.json>`, record which ones in the run notes.

## Maxwell (EPYC 9475F + H200 NVL)

On a login node, from the root of the checkout:

```bash
bash benchmarks/comparison/paper-0.22.0/submit-maxwell.sh quick
# wait for the job; read benchmark-results/2026-12-30-maxwell-quick/ (see above)
export PYFAI_PATCHED_WHEEL=/path/to/pyfai-2026.9.0-cp311-cp311-linux_x86_64.whl
bash benchmarks/comparison/paper-0.22.0/submit-maxwell.sh all
```

The patched wheel from the 0.16.0 rerun can be used again. Without it the
patched job is skipped, and no 2D pyFAI full-splitting rows are measured.
Optional settings are described at the top of the script. The new azint pin and
Dioptrin version give a new environment cache key, so the first job builds a new
environment by itself.

| Result directory | Contents | `--time` |
| --- | --- | --- |
| `2026-12-30-maxwell-quick` | installation check; builds the environment | 0:30 |
| `2026-12-30-maxwell-f64-1d` | primary float64 1D; 3 trials of 3 x 1 s | 12:00 |
| `2026-12-30-maxwell-f64-2d-fine` | primary float64 2D, `2000x360` | 12:00 |
| `2026-12-30-maxwell-f64-2d-coarse` | primary float64 2D, `1000x72` | 12:00 |
| `2026-12-30-maxwell-f64-2d-pyfai-patched` | patched pyFAI full splitting, both cakes; 3 trials | 12:00 |
| `2026-12-30-maxwell-ablation-paths` | Dioptrin CPU only, call paths; 1 trial | 4:00 |
| `2026-12-30-maxwell-f32-1d` | float32 inputs, 1D; 1 trial | 6:00 |
| `2026-12-30-maxwell-f32-2d` | float32 inputs, 2D; 1 trial | 8:00 |
| `2026-12-30-maxwell-cuda-f64` | CUDA with `--gpu-precision f64`; 1 trial | 4:00 |

## What to collect

Collect the same files as in the
[0.16.0 rerun](../2026-11-25-paper-0.16.0/README.md#what-to-collect), with the
new date and version in their names, and archive them outside Git in a folder
`2026-12-30-paper-0.22.0/`. Add short run notes for each computer.

## Measured results

The Mac and Maxwell results are archived outside Git in
`2026-12-30-paper-0.22.0/`, with run notes for each computer.

- **Mac:** measured on 30 December 2026 at commit `012c753`. All 620 cases
  completed without failures or skips. 40 more cases, 2D `pyfai-full` on the CPU,
  followed on 31 December in a separate environment with the patched pyFAI
  (`2026-12-30-macos-cpu-pyfai-patched-2d`), also without failures or skips. The
  Dioptrin source was identical.
- **Maxwell:** measured on 30 and 31 December 2026 at commit `012c753`. All 2660
  cases of the eight jobs completed without failures or skips. The quick check
  failed only in 2D `pyfai-full` and `pyfai-full-omp` cases (the pyFAI bug above).
- **Windows:** not planned. The paper uses the Mac and Maxwell only.

Dioptrin is faster than azint and pyFAI in every float64 CPU case on both
computers. Median speed-ups of `dioptrin-pyfai_full` with 8 workers and no
uncertainties, over all datasets, workloads and cakes:

| Compared with | Mac 1D | Mac 2D | Maxwell 1D | Maxwell 2D |
| --- | --- | --- | --- | --- |
| `azint` | 6.7x | 5.8x | 9.5x | 7.6x |
| `azint-cached` | 3.2x | 2.5x | 6.5x | 4.6x |
| `pyfai-bbox` | 10.8x | 12.2x | 25.3x | 16.3x |
| `pyfai-full` | 11.0x | 12.8x (patched) | 26.9x | 16.6x (patched) |

When using the numbers:

- Use the medians of the trials. On Maxwell, 78 of the 1110 cases with three
  trials vary by more than 15 %, up to 52 %. All are azint or pyFAI, mostly
  `azint-cached` at 4 and 8 workers.
- Pilatus has one image, which is repeated in every call. On the Mac this makes
  its `1000x72` cake without uncertainties slower than with 0.21.1. A separate
  check with 32 different frames of that size was faster than 0.21.1.
- CUDA rows of the `2000x360` cake with `frames` are 10 to 24 % lower than in the
  0.16.0 rerun, which used 4 distinct images. The `repeated` rows are not lower.
  The cause was not investigated.

**Superseded:** the Mac was measured with 0.21.1 at commit `14bf86a` on
30 December 2026 (620 cases, no failures, result names `2026-12-25-macos-*`).
Those runs used 4 distinct images and the earlier CPU 2D batch code. They are
kept in the archive folder `2026-12-25-paper-0.21.1/` and are not used for the
paper.
