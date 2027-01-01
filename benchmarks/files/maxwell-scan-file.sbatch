#!/bin/bash
#SBATCH --job-name=dioptrin-scan
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=01:30:00
#SBATCH --output=dioptrin-scan-%j.out
# Generated 625-frame Eiger2 9M map to patterns: dioptrin-io 0.4.5 with Dioptrin 0.22.0.
#   sbatch --partition=upex --constraint='H200&GPUx1' benchmarks/files/maxwell-scan-file.sbatch
# Submit from the root of the Dioptrin checkout. The node needs internet access. The map is
# generated on the node and kept in /dev/shm, so that it is in memory during the timing.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"; SRC=$SLURM_SUBMIT_DIR/benchmarks/files; test -f "$SRC/generate_dac_map.py"
O=$SLURM_SUBMIT_DIR/benchmark-results/maxwell-scan-file-$SLURM_JOB_ID; mkdir -p "$O"
B=$(mktemp -d "${TMPDIR:-/tmp}/dioptrin-scan.XXXXXX"); M=$(mktemp -d /dev/shm/dioptrin-scan.XXXXXX)
trap 'rm -rf "$B" "$M"' EXIT
lscpu > "$O/lscpu.txt"; hostname > "$O/hostname.txt"; git rev-parse HEAD > "$O/commit.txt"; cp "$SRC"/* "$O/"

export UV_CACHE_DIR=$B/uv-cache UV_PYTHON_INSTALL_DIR=$B/uv-python UV_INSTALL_DIR=$B/uv UV_NO_MODIFY_PATH=1
curl -LsSf https://astral.sh/uv/install.sh | sh
"$B/uv/uv" venv -q --python 3.13 "$B/venv"
"$B/uv/uv" pip install -q --python "$B/venv/bin/python" numpy==2.6.0 h5py==3.14.0 hdf5plugin==7.1.0
"$B/venv/bin/python" "$SRC/generate_dac_map.py" "$M" --workers 32 | tee "$O/generate.log"
"$B/venv/bin/python" "$SRC/prepare.py" "$M" | tee -a "$O/generate.log"
sha256sum "$M/dac_map.h5" "$M/mask.u8" | tee "$O/sha256.txt"
cp "$M/dac_map.poni" "$M/ref.json" "$O/"

export RUSTUP_HOME=$B/rustup CARGO_HOME=$B/cargo
curl -sSf https://sh.rustup.rs | sh -s -- -y --no-modify-path --profile minimal --default-toolchain 1.101.0
export PATH=$CARGO_HOME/bin:$PATH
git clone -q --depth 1 --branch v0.4.5 https://github.com/CPrescher/dioptrin-io "$B/io"; cd "$B/io/benchmarks/fused-eiger"
sed -i 's/dioptrin = "=0.12.0"/dioptrin = "=0.22.0"/' Cargo.toml; rm -f Cargo.lock
sed -i 's/for workers in \[1, 8\]/for workers in [8, 48, 96]/' src/main.rs
RUSTFLAGS='-C target-cpu=native' cargo build --release
cp Cargo.lock "$O/"
target/release/fused-eiger-bench "$M/dac_map.h5" "$M/dac_map.poni" "$M/mask.u8" "$M/ref.json" "$O/native-file.json" 5 2>&1 | tee "$O/native-file.log"
echo "finished: $O"
