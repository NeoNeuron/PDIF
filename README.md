# PDIF

Standalone causality-estimation core split out of the `causal4-dev` monorepo. This repo contains just the
`causal4` Python package and the `Causality/` C++ estimator it wraps (`bin/calCausality`) — none of the
network simulators or paper-specific figure/analysis code, which live in their own downstream repos
(`causal4reconstruction`, `pdif-net-recon`, `cpd-tdcc-recon`) that depend on this one.

## Install

```bash
pip install git+https://github.com/NeoNeuron/PDIF.git
```

That's it — no separate `make` step. Building the `bin/calCausality` C++ binary is integrated into
`pip install` itself (see "How the build works" below), so a plain `pip install` (or `pip install -e .` for
local development) leaves you with a working `causal4.Causality.CausalityEstimator` immediately:

```python
from causal4.Causality import CausalityEstimator
```

See [`tutorial.ipynb`](tutorial.ipynb) for a worked example of running `CausalityEstimator` end-to-end.

For local development against a clone:

```bash
git clone https://github.com/NeoNeuron/PDIF.git
cd PDIF
pip install -e .
```

Note: the Python dependencies pinned in `requirements.txt` (notably `numpy==1.24.3`) target **Python 3.11**, per
the original monorepo's documented environment (`conda create -n causal4 python=3.11 ...`). On Python 3.12+,
`numpy==1.24.3` has no prebuilt wheel and its legacy sdist build pulls in a `setuptools` version incompatible
with 3.12's removed `distutils` module — either use a Python 3.11 environment, or relax the `numpy` pin for
newer interpreters.

## C/C++ dependencies (still required — building the binary still needs a compiler + these libraries)

- [`Eigen`](https://eigen.tuxfamily.org): vector/matrix operations
- [`boost`](http://www.boost.org/users/download/) (`program_options` only)
- OpenMP: bundled with GCC on Linux; on macOS, Apple Clang has no built-in OpenMP, so `libomp` must be installed
  separately (see below)

#### Linux (Ubuntu)

```bash
sudo apt-get update
sudo apt-get install libeigen3-dev libboost-all-dev
```

#### macOS

```bash
brew install boost eigen libomp
```

The `makefile` auto-detects macOS (`uname -s == Darwin`) and adds the Homebrew include/lib paths for `libomp`,
`eigen`, and `boost` automatically. Apple Clang (the default `clang++` from Xcode Command Line Tools) is used as
the compiler; Homebrew GCC is intentionally *not* required or recommended, since mixing Homebrew GCC (libstdc++)
with Homebrew Boost (built against libc++) in one binary risks ABI mismatches.

#### Windows (MSYS2 / MinGW-w64)

Install [MSYS2](https://www.msys2.org/), then from an **MSYS2 MINGW64** shell:

```bash
pacman -S mingw-w64-x86_64-gcc mingw-w64-x86_64-make mingw-w64-x86_64-boost mingw-w64-x86_64-eigen3
```

Native MSVC builds are not supported; this repo targets the MinGW-w64 toolchain specifically.

## How the build works

`setup.py` runs `make bin/calCausality` and copies the resulting binary into `causal4/bin/calCausality` as a
module-level step, before `setuptools.setup(...)` is even called. Because setuptools' `build_meta` backend
re-executes `setup.py` as a script for every PEP 517 hook (`build_wheel`, `build_editable`, `build_sdist`, ...),
this fires uniformly for `pip install .`, `pip install -e .`, and `pip install git+<url>` alike — no `cmdclass`
plumbing needed, and it behaves the same whether pip's editable install points back at this source tree or at a
built wheel. `causal4/__init__.py`'s `c_program` path (`Path(__file__).parent/'bin'/'calCausality'`) assumes the
binary lives inside the installed `causal4` package itself, which is what `package_data`/`include_package_data`
ships.

You can still build just the C++ side directly for development/debugging, without touching Python packaging:

```bash
make all -j        # builds bin/calCausality
make debug -j      # same, with -DDEBUG
make clean         # removes bin/
```

## What's in this repo vs. the paper repos

- `causal4/` — the Python package: `Causality.py` (`CausalityEstimator`, wraps the C++ binary), `utils.py`
  (feature matching, reconstruction pipelines, binarization), `io.py`, `myplot.py`, `figrc.py`, `downsample.py`,
  `ddc.py`, `causal_continuous.py`, `calcium_dynamics.py`.
- `Causality/` — the C++ estimator source (`main.cpp`, `Compute_Causality.cpp/h`, `Run_model.cpp/h`).
- `include/` — shared C++ headers needed to compile `Causality/`.

Network simulators (HH, Lorenz, Rossler, Logistic, FN, ML and their continuous-output variants) are **not**
here — each downstream paper repo carries its own copy of only the simulator families it actually uses, since
those are simulation code, not causality-estimation code.
