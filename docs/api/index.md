# API reference

The `pdif` package. Importing `pdif` imports all of its submodules.

| Module | Contents |
|--------|----------|
| {doc}`pdif.pdif <pdif.pdif>` | {class}`~pdif.pdif.CausalityEstimator`, the main entry point, and the wrapper around `calPDIF` |
| {doc}`pdif.utils <pdif.utils>` | binarization, feature matching, reconstruction and accuracy analysis |
| {doc}`pdif.io <pdif.io>` | reading and writing spike-train and voltage files |
| {doc}`pdif.causal_continuous <pdif.causal_continuous>` | causality measures for continuous signals in pure Python |
| {doc}`pdif.myplot <pdif.myplot>`, {doc}`pdif.figrc <pdif.figrc>` | reconstruction figures and plotting helpers |
| {doc}`pdif.downsample <pdif.downsample>` | random and refractory downsampling of spike trains |
| {doc}`pdif.calcium_dynamics <pdif.calcium_dynamics>` | calcium-imaging signals from spike trains |

```{eval-rst}
.. data:: pdif.c_program

   :class:`pathlib.Path` of the compiled ``calPDIF`` binary inside the installed
   package.
```

```{toctree}
:hidden:
:maxdepth: 1

pdif.pdif
pdif.utils
pdif.io
pdif.causal_continuous
pdif.myplot
pdif.figrc
pdif.downsample
pdif.calcium_dynamics
```
