#!/usr/bin/env python3
"""Time CPU batch2d of two revisions on batches of 32 different frames.

    python3 scripts/check_batch2d_speed.py                 # 0.21.1 against HEAD
    python3 scripts/check_batch2d_speed.py --workers 1 8 16
    python3 scripts/check_batch2d_speed.py --before v0.21.0 --after main

Made to check on x86 that gathered strips (src/lut/prepared/gathered.rs), whose
limits were tuned on an Apple M4 Pro, are not slower than the four-frame tiles.

Both revisions are built as Python wheels in temporary git worktrees, with the
same dependencies and the CPU flags of the paper benchmark (native; x86-64-v3
on Windows; ``--portable`` for none). The timing runs then alternate (before,
after, after, before), so that drift hits both alike. Each value is the median
frames per second of its runs. The outputs of both revisions must be bit for bit
the same.

Needs git and a Rust toolchain. If this Python has no numpy, or maturin is not
on the PATH, both are installed with pip into a temporary environment. Needs
about 5 GB of free memory for the 9-megapixel frames. Run it on an otherwise idle
machine. Results go to ``benchmark-results/batch2d-speed-<time>/``; the
temporary files are removed at the end.
"""
import argparse
import datetime as dt
import hashlib
import importlib.util
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
N_FRAMES = 32
CAKES = ((2000, 360), (1000, 72))
# Name: (pixels per side, sample distance in m), 75 um pixels.
SIZES = {"0.25M": (512, 0.04), "1M": (1024, 0.08), "4M": (2048, 0.16), "9M": (3072, 0.23)}
PONI = """poni_version: 2
Detector: Detector
Detector_config: {{"pixel1": 7.5e-05, "pixel2": 7.5e-05}}
Distance: {distance}
Poni1: {poni1}
Poni2: {poni2}
Rot1: 0.012
Rot2: -0.008
Rot3: 0.02
Wavelength: 5e-11
"""


def measure(package, sizes, seconds):
    """Child process: time every case with the build in `package`."""
    sys.path.insert(0, package)
    import dioptrin
    import numpy as np

    if not Path(dioptrin.__file__).resolve().is_relative_to(Path(package).resolve()):
        raise SystemExit(f"wrong dioptrin imported: {dioptrin.__file__}")
    rows = []
    for name in sizes:
        side, distance = SIZES[name]
        rng = np.random.default_rng(1)
        base = rng.poisson(100, (side, side)).astype(np.float64)
        frames = [np.roll(base, i * 7919) for i in range(N_FRAMES)]
        mask = (rng.random((side, side)) < 0.02).astype(np.uint8)
        with tempfile.TemporaryDirectory() as folder:
            poni = Path(folder) / "geometry.poni"
            poni.write_text(
                PONI.format(
                    distance=distance, poni1=side * 7.5e-5 * 0.47, poni2=side * 7.5e-5 * 0.53
                )
            )
            for n_radial, n_azimuthal in CAKES:
                ai = dioptrin.Integrator(
                    str(poni), method="pixel_split", unit="2th_deg", polarization_factor=0.965
                )
                ai.set_mask(mask)
                digest = hashlib.sha256()
                for entry in ai.batch2d(frames, n_radial, n_azimuthal):
                    digest.update(entry.result.intensity_array.tobytes())
                times = []
                started = time.perf_counter()
                while len(times) < 3 or time.perf_counter() - started < seconds:
                    t = time.perf_counter()
                    results = ai.batch2d(frames, n_radial, n_azimuthal)
                    times.append(time.perf_counter() - t)
                    del results
                rows.append(
                    dict(
                        size=name,
                        cake=f"{n_radial}x{n_azimuthal}",
                        fps=N_FRAMES / statistics.median(times),
                        sha256=digest.hexdigest(),
                    )
                )
    print(json.dumps(rows))


def run(cmd, **kwargs):
    print("+", " ".join(map(str, cmd)), flush=True)
    subprocess.run([str(c) for c in cmd], check=True, **kwargs)


def tools(work):
    """(python, maturin command), from this environment or a temporary one."""
    if importlib.util.find_spec("numpy") and shutil.which("maturin"):
        return sys.executable, ["maturin"]
    run([sys.executable, "-m", "venv", work / "venv"])
    windows = os.name == "nt"
    python = work / "venv" / ("Scripts/python.exe" if windows else "bin/python")
    run([python, "-m", "pip", "install", "--quiet", "numpy", "maturin>=1.4,<2"])
    return str(python), [str(python), "-m", "maturin"]


def build_flags(portable):
    if portable:
        return ""
    windows_x64 = os.name == "nt" and platform.machine().lower() in ("amd64", "x86_64")
    return f"-C target-cpu={'x86-64-v3' if windows_x64 else 'native'}"


def build(revision, label, work, python, maturin, env, lock):
    """Build `revision` in its own worktree; return the unpacked package."""
    tree, wheels, package = (work / f"{label}-{part}" for part in ("src", "wheel", "package"))
    run(["git", "worktree", "add", "--quiet", "--detach", tree, revision], cwd=ROOT)
    try:
        if lock.exists():  # same dependency versions for both builds
            shutil.copy(lock, tree / "Cargo.lock")
        run(
            [*maturin, "build", "--release", "--features", "python", "--interpreter", python]
            + ["--target-dir", work / "target", "--out", wheels],
            cwd=tree,
            env=env,
        )
        shutil.copy(tree / "Cargo.lock", lock)
    finally:
        run(["git", "worktree", "remove", "--force", tree], cwd=ROOT)
    (wheel,) = wheels.glob("*.whl")
    with zipfile.ZipFile(wheel) as archive:
        archive.extractall(package)
    return package


def cpu_name():
    try:
        if sys.platform == "linux":
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
        if sys.platform == "darwin":
            command = ["sysctl", "-n", "machdep.cpu.brand_string"]
            return subprocess.run(command, capture_output=True, text=True).stdout.strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--before", default="a3ece81", help="default: %(default)s (0.21.1)")
    parser.add_argument("--after", default="HEAD")
    parser.add_argument("--workers", nargs="+", type=int, default=[1, 8])
    parser.add_argument("--sizes", nargs="+", choices=SIZES, default=list(SIZES))
    parser.add_argument("--seconds", type=float, default=0.5, help="minimum time per case and run")
    parser.add_argument("--portable", action="store_true", help="build without CPU-specific flags")
    parser.add_argument("--measure", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.measure:
        measure(args.measure, args.sizes, args.seconds)
        return
    for tool in ("git", "cargo"):
        if not shutil.which(tool):
            raise SystemExit(f"{tool} not found on the PATH")

    commits = {}
    for label in ("before", "after"):
        commits[label] = subprocess.run(
            ["git", "rev-parse", "--verify", getattr(args, label) + "^{commit}"],
            cwd=ROOT, check=True, capture_output=True, text=True,
        ).stdout.strip()  # fmt: skip
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    flags = build_flags(args.portable)
    env["RUSTFLAGS"] = f"{env.get('RUSTFLAGS', '')} {flags}".strip()

    work = Path(tempfile.mkdtemp(prefix="dioptrin-speed-"))
    fps, digests = {}, {}
    try:
        python, maturin = tools(work)
        packages = {
            label: build(commit, label, work, python, maturin, env, work / "Cargo.lock")
            for label, commit in commits.items()
        }
        for workers in args.workers:
            for label in ("before", "after", "after", "before"):
                print(f"timing: {label}, {workers} worker(s)", flush=True)
                command = [python, __file__, "--measure", packages[label]]
                command += ["--seconds", args.seconds, "--sizes", *args.sizes]
                output = subprocess.run(
                    [str(c) for c in command],
                    env=env | {"RAYON_NUM_THREADS": str(workers)},
                    check=True, stdout=subprocess.PIPE, text=True,
                ).stdout  # fmt: skip
                for row in json.loads(output):
                    case = (row["size"], row["cake"], workers)
                    fps.setdefault(case, {}).setdefault(label, []).append(row["fps"])
                    digests.setdefault(case, set()).add(row["sha256"])
    finally:
        shutil.rmtree(work, ignore_errors=True)

    lines = [
        f"CPU: {cpu_name()} ({platform.system()} {platform.machine()})",
        f"before {commits['before'][:9]}, after {commits['after'][:9]}, "
        f"build flags: {env['RUSTFLAGS'] or 'none'}",
        "",
        f"{'size':>6} {'cake':>9} {'workers':>7} {'before':>8} {'after':>8} {'ratio':>6}  result",
    ]
    slower = different = 0
    for (size, cake, workers), values in fps.items():
        before, after = (statistics.median(values[k]) for k in ("before", "after"))
        ratio = after / before
        same = len(digests[size, cake, workers]) == 1
        slower += ratio < 0.95
        different += not same
        verdict = "SLOWER" if ratio < 0.95 else "faster" if ratio > 1.05 else "same speed"
        lines.append(
            f"{size:>6} {cake:>9} {workers:>7} {before:>8.0f} {after:>8.0f} {ratio:>6.2f}  "
            + verdict + ("" if same else ", OUTPUT DIFFERS")
        )  # fmt: skip
    lines += ["", f"{len(fps)} cases: {slower} slower by more than 5 %, {different} with different output"]
    text = "\n".join(lines)
    out = ROOT / "benchmark-results" / f"batch2d-speed-{dt.datetime.now():%Y%m%d-%H%M%S}"
    out.mkdir(parents=True)
    (out / "summary.txt").write_text(text + "\n")
    cases = [
        dict(size=s, cake=c, workers=w, fps=v, same_output=len(digests[s, c, w]) == 1)
        for (s, c, w), v in fps.items()
    ]
    (out / "results.json").write_text(json.dumps(dict(commits=commits, cases=cases), indent=1))
    print(f"\n{text}\n\nSaved in {out}")
    sys.exit(1 if different else 0)


if __name__ == "__main__":
    main()
