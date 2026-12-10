# Setup

How to get a working environment for the authors' code, including the fixes we needed. Tested on Linux (x86_64) with 2 CPU cores, about 7 GB RAM and no GPU.

## 1. Get the authors' code at the exact version we tested

```bash
git clone https://github.com/cassidylaidlaw/effective-horizon.git ~/effective-horizon
cd ~/effective-horizon
git checkout 1a83eb7fe922b5911d7606728455d65f1953a785   # 2024-06-26, the version we tested
```

## 2. Python 3.10 environment

The repo supports Python 3.8–3.10 only (MiniGrid does not support 3.11+). We used [uv](https://docs.astral.sh/uv/) to get Python 3.10:

```bash
pip install uv
uv python install 3.10
uv venv -p 3.10 ~/eh-venv
source ~/eh-venv/bin/activate
cd ~/effective-horizon
uv pip install -e ".[sb3]" pytest
uv pip install "setuptools<70"     # FIX 1: see below
```

`requirements-frozen.txt` lists the exact versions we ended up with (e.g. stable-baselines3 2.2.1, gymnasium 0.29.1, minigrid 2.2.1, torch 2.14.1).

**FIX 1: missing `setuptools`.** The training script imports `sacred`, which needs `pkg_resources` from `setuptools`. The repo doesn't list it, and fresh environments don't include it. Without it, `from effective_horizon.sb3.train import ex` fails, and the SB3 tests fail with a misleading `NameError: name 'train_ex' is not defined`.

## 3. Atari ROMs (only needed for Atari environments)

The normal route is `AutoROM --accept-license`. If that works on your machine, use it.

**FIX 2 (our workspace only):** AutoROM's download was blocked, so we copied the ROM files out of the `ale-py` 0.10.1 wheel, which bundles them, into AutoROM's folder. The installed `ale-py` stays at 0.8.1.

```bash
pip download --no-deps ale-py==0.10.1 --python-version 3.10 --only-binary=:all: --platform manylinux_2_17_x86_64
unzip -o ale_py-0.10.1-*.whl 'ale_py/roms/*'
mkdir -p ~/eh-venv/lib/python3.10/site-packages/AutoROM/roms
cp ale_py/roms/*.bin ~/eh-venv/lib/python3.10/site-packages/AutoROM/roms/
```

## 4. Julia (needed for the MDP analysis and GORP scripts)

The authors recommend Julia 1.8 or later; their `Manifest.toml` uses an old format. We used **Julia 1.9.4**.

- Normal route: install from https://julialang.org/downloads/, then
  `julia --project=EffectiveHorizon.jl -e 'using Pkg; Pkg.instantiate()'`.
- **FIX 3 (our workspace only):** the official Julia servers were blocked, so we installed Julia 1.9.4 from conda-forge (`micromamba create -p ~/jl -c conda-forge julia=1.9.4`) and set `JULIA_PKG_SERVER=""` so packages come straight from GitHub. The outputs were identical to the authors'.

Before running Julia scripts:

```bash
cd ~/effective-horizon
export PYTHONPATH=$(pwd)
export PYTHON=~/eh-venv/bin/python   # lets Julia's PyCall find the right Python
```

## 5. Run the tests

```bash
cd ~/effective-horizon && source ~/eh-venv/bin/activate
python -m pytest tests/test_deterministic_mdps.py tests/test_training_sb3.py -q -W ignore
```

Expected: everything passes except `test_pretrain_atari_bc`. That test fails because PyTorch ≥ 2.6 refuses to load the old checkpoint by default (`weights_only`). It only affects the exploration-policy experiments (claim C4).

## 6. Performance tip

On machines with few cores, set `OMP_NUM_THREADS=1` for each training run. Without it, parallel runs fight over the CPU, and we saw about a 10× slowdown. `scripts/run_rl_check.sh` already does this.
