# Rename map: causal4 → pdif

Reference for updating the downstream repos that depend on this one (`pdif-net-recon`, `cpd-tdcc-recon`,
and `causal4reconstruction`, all pinned via `pip install git+https://github.com/NeoNeuron/PDIF.git`) after
this repo's rename. **Class and function names inside the Python module are unchanged — only the
package/module/file/folder/binary names moved.** Updating those downstream repos is not part of this change;
this file is only the reference for doing that later.

## Python package

| Old | New |
|---|---|
| `causal4` (package name, `pip install`/`import causal4`) | `pdif` |
| `causal4/` (directory) | `pdif/` |
| `causal4/Causality.py` | `pdif/pdif.py` |
| `causal4/__init__.py` | `pdif/__init__.py` (`c_program` now points at `bin/calPDIF`) |
| `causal4/ddc.py` | **removed** — split into an independent `ddc` repo (not yet created as of this doc). Code doing `from causal4.ddc import ...` has no replacement in this repo anymore; wait for the standalone `ddc` repo before migrating that import. |
| `causal4.Causality.CausalityEstimator` (import path) | `pdif.pdif.CausalityEstimator` |
| `causal4.Causality.CausalityFileName` (import path) | `pdif.pdif.CausalityFileName` |
| `causal4.Causality.mask_tag` / `.run` (import path) | `pdif.pdif.mask_tag` / `.run` |
| `causal4.utils` | `pdif.utils` (filename unchanged, new parent package) |
| `causal4.io`, `.downsample`, `.causal_continuous`, `.calcium_dynamics`, `.myplot`, `.figrc` | `pdif.io`, `.downsample`, `.causal_continuous`, `.calcium_dynamics`, `.myplot`, `.figrc` (filenames unchanged, new parent package) |
| Class/function names (`CausalityEstimator`, `CausalityFileName`, `mask_tag`, `run`, everything in `utils.py`, etc.) | **unchanged** — only the module path they live under changed. |

## C++ source

| Old | New |
|---|---|
| `Causality/` (directory) | `source/` |
| `Causality/main.cpp` | `source/main.cpp` (filename unchanged) |
| `Causality/Compute_Causality.cpp` | `source/compute_causality.cpp` |
| `Causality/Compute_Causality.h` | `source/compute_causality.h` |
| `Causality/Run_model.cpp` | `source/run_model.cpp` |
| `Causality/Run_model.h` | `source/run_model.h` |
| `Causality/README.md` | `source/README.md` |
| `include/Random.h`, `include/Find_cubic_hermite_root.h`, `include/mkdir.h` | **deleted** — dead code, unused by anything in this repo (leftover support headers for the network simulators that intentionally don't live here) |
| `include/common_header.h`, `include/npy_io.h`, `include/fmath.hpp` | unchanged |
| `makefile`'s `sim*`/`HEADERS_*` targets (`simHH`, `simLorenz`, `simRossler`, ..., and their `HEADERS_HH`/`HEADERS_Lorenz`/etc. variables) | **deleted** — referenced simulator source directories (`HH/`, `Lorenz/`, etc.) that don't exist in this repo |

## Binary

| Old | New |
|---|---|
| `calCausality` (binary name) | `calPDIF` |
| `bin/calCausality` | `bin/calPDIF` |
| `causal4/bin/calCausality` (installed location) | `pdif/bin/calPDIF` |

## What downstream repos need to change

- The `pip install git+https://github.com/NeoNeuron/PDIF.git` dependency URL is unchanged — only the
  installed package name changed. Every `import causal4` / `from causal4.X import Y` in downstream code must
  become `import pdif` / `from pdif.X import Y`.
- `from causal4.Causality import CausalityEstimator` → `from pdif.pdif import CausalityEstimator`.
- Any code referencing `causal4.c_program`, `causal4.Causality.mask_tag`, or shelling out to `calCausality`
  by name/path must switch to `pdif.c_program`, `pdif.pdif.mask_tag`, `calPDIF`.
- Any code importing `causal4.ddc` has no replacement here anymore — wait for the standalone `ddc` repo.
- If any downstream repo vendors or copies this repo's `include/` headers or `makefile` for its own simulator
  builds, note that `Random.h`, `Find_cubic_hermite_root.h`, `mkdir.h`, and the makefile's simulator targets
  no longer exist here — those repos already carry their own copies of simulator code per the "no simulator
  code in this repo" convention, so this should only matter if something was copy-pasted directly from here.

Actual edits to `pdif-net-recon`, `cpd-tdcc-recon`, and `causal4reconstruction` are out of scope for this
change and happen later, separately.
