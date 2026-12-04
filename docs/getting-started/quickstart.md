# Quickstart

This page shows the whole pipeline on your own data in four steps. The
{doc}`../tutorials/index` run the same steps on simulated networks, with plots.

## What you need

- A folder that holds your recording. `pdif` reads its inputs from this folder
  and writes its results into a `causality_data/` subfolder there.
- The number of nodes `N` and the length of the recording `T` (in ms, or in
  whatever time unit your files use).
- Either **spike trains** in `<name>_spike_train.dat` (or `.npy`), or
  **continuous signals** in `<name>_voltage.npy`, where `<name>` contains no underscore. Both formats are described in
  {doc}`../user-guide/data-formats`.

## 1. Binarize continuous signals (skip for spike trains)

PDIF works on binary event trains. For continuous signals, {func}`pdif.utils.binarize`
marks an event each time a node's signal crosses a threshold upward, with an
optional refractory period:

```python
from pathlib import Path
from pdif.utils import binarize

path = Path("data")
spk_file = binarize(path / "HH_voltage.npy",
                    N=100, threshold=-50, ref=3, T=1e7)
# -> data/HH_th=-50.00ref=3.00_spike_train.dat
```

The output name is built from the part of the input name before its first
underscore, so give each recording a name without underscores.

## 2. Choose the parameters and the time delay

{class}`~pdif.pdif.CausalityEstimator` holds the settings of one estimation.
`order=(k, l)` are the history lengths of the target and the source, `dt` is the
bin width used to binarize the event trains. With `k = l = 1`, PDIF only needs
the right time delay $\tau$, which {meth}`~pdif.pdif.CausalityEstimator.get_optimal_delay`
picks by maximizing the delayed mutual information averaged over pairs:

```python
import numpy as np
from pdif.pdif import CausalityEstimator

est = CausalityEstimator(path, spk_file.name, N=100, T=1e7,
                         dt=0.5, order=(1, 1), n_thread=8)
tau = est.get_optimal_delay(np.arange(0, 5, 0.5))   # same unit as T
```

## 3. Estimate PDIF for every ordered pair

```python
df = est.fetch_data(new_run=True)
df[["pre_id", "post_id", "TE"]].head()
```

`fetch_data` runs `calPDIF` if no result exists for these settings and returns a
{class}`pandas.DataFrame` with one row per ordered pair. The `TE` column is the
PDIF value from `pre_id` (source) to `post_id` (target). Results are cached on
disk, so a second call returns at once. {doc}`../user-guide/output` lists every
column.

## 4. Threshold the values into a network

PDIF values of connected and unconnected pairs form two well-separated modes on a
log scale. {func}`pdif.utils.reconstruction_analysis_TE` fits a two-component
Gaussian mixture to $\log_{10}$ PDIF and thresholds between the modes, which needs
no ground truth:

```python
from pdif.utils import match_features, reconstruction_analysis_TE

data = match_features(df, N=100)          # adds log10 columns
df_recon, df_fig = reconstruction_analysis_TE(data, nbins=60, algorithm="EM")

edges = df_recon.loc[df_recon["recon-gauss-TE"] == 1, ["pre_id", "post_id"]]
```

If you know the true connectivity (for simulated networks), pass it to
`match_features` and the same call reports accuracy and ROC AUC:

```python
data = match_features(df, N=100, conn_file=path / "connect_matrix.npy")
df_recon, df_fig = reconstruction_analysis_TE(data, nbins=60, algorithm="EM")
df_fig.loc["TE", ["acc_gauss", "auc_svm"]]   # accuracy of the blind threshold, ROC AUC
```

## Next steps

- {doc}`../tutorials/01_quickstart` runs these steps end to end on a simulated network.
- {doc}`../user-guide/parameters` explains how to choose `dt`, `order` and the delay.
