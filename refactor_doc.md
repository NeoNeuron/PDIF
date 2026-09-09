# Refactor this project PDIF

- [x] Rename package from `causal4` to `pdif`;
- [x] Rename `Causality.py` to `pdif.py`;
- [x] remove `ddc.py` from this repo (recoverable from git history) and confirm no `ddc` dependency exists in
      `setup.py` to remove;
- [ ] split `ddc.py` out to form an independent repo `ddc` (for the DDC estimator) — deferred, needs the new
      repo's location/permissions;
- [x] Rename C++ source folder from `Causality` to `source`;
- [x] Update the C++ binary name from `calCausality` to `calPDIF`;
- [x] Rename *.h and *.cpp files in 'source' to match with lowercases;
- [x] Update the all `README.md` and `setup.py` to reflect the new package name and binary name;
- [x] update tutorials.ipynb to reflect the new package name and binary name;
- [x] Creating a mapping MD file to track you change and note the correspondence between the old and new
      names (`RENAME_MAP.md`);
- [ ] update the `pdif-net-recon`, and `cpd-tdcc-recon` repos accordingly after this refactor is done, with my
      extra permissions.

Bonus cleanup done along the way (not originally listed): removed dead C++ code unused by anything in this
repo — `include/Random.h`, `include/Find_cubic_hermite_root.h`, `include/mkdir.h`, and the makefile's
vestigial `sim*`/`HEADERS_*` simulator-build targets (referenced `HH/`, `Lorenz/`, etc. directories that don't
exist here).