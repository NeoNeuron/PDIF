# Refactor this project PDIF

- [ ] Rename package from `causal4` to `pdif`;
- [ ] Rename `Causality.py` to `pdif.py`;
- [ ] split `ddc.py` out to form an independent repo `ddc` (for the DDC estimator); remove `ddc.py` from this repo and remove the `ddc` dependency from `setup.py`;
- [ ] Rename C++ source folder from `Causality` to `source`;
- [ ] Update the C++ binary name from `calCausality` to `calPDIF`;
- [ ] Rename *.h and *.cpp files in 'source' to match with lowercases;
- [ ] Update the all `README.md` and `setup.py` to reflect the new package name and binary name;
- [ ] update tutorials.ipynb to reflect the new package name and binary name;
- [ ] Creating a mapping MD file to track you change and note the correspondence between the old and new names; I will use this as a reference to update the downstream repos that depend on this one; Remember to update the `pdif-net-recon`, and `cpd-tdcc-recon` repos accordingly after this refactor is done, with my extra permissions.