---
html_theme.sidebar_secondary.remove: true
---

# PDIF

::::{div} pdif-hero

:::{div} pdif-tagline
**Pairwise Delayed Information Flow**: reconstruct the structural connectivity of a
nonlinear network from its activity, one pair of nodes at a time.
:::

```{image} _static/pipeline.jpg
:alt: The PDIF pipeline. Continuous activity is binarized, pairwise delayed information flow is estimated for every ordered pair, and a bimodal threshold separates connected from unconnected pairs.
:class: pdif-pipeline
```

::::

`pdif` is a Python package around a fast C++ estimator. It turns recorded activity
(spike trains, or continuous signals that it binarizes for you) into a
pairwise, time-delayed transfer-entropy score for every ordered pair of nodes, then
separates connected pairs from unconnected ones without needing the ground truth.
Because each score involves only two nodes, the number of joint states stays at
$2^{k+l+1}$ however large the network is.

```python
import numpy as np
from pdif.pdif import CausalityEstimator

est = CausalityEstimator("data", "my_network", N=100, T=1e7, dt=0.5, order=(1, 1))
est.get_optimal_delay(np.arange(0, 5, 0.5))   # pick the time delay tau
pdif_values = est.fetch_data(new_run=True)     # one row per ordered pair
```

::::{grid} 1 2 2 2
:gutter: 3

:::{grid-item-card} {fas}`download` Getting started
:link: getting-started/installation
:link-type: doc

Install the package and the C++ estimator, then reconstruct your first network
in a few lines.
:::

:::{grid-item-card} {fas}`graduation-cap` Tutorials
:link: tutorials/index
:link-type: doc

Executed notebooks that simulate small networks and walk through the full
pipeline, from raw activity to a reconstructed adjacency matrix.
:::

:::{grid-item-card} {fas}`book-open` User guide
:link: user-guide/index
:link-type: doc

The method, file formats, how to choose $k$, $l$, $\tau$ and $\Delta t$, and how
to read the estimator's output.
:::

:::{grid-item-card} {fas}`code` API reference
:link: api/index
:link-type: doc

Every public function and class in the `pdif` package, generated from the
docstrings.
:::

::::

## Citing PDIF

If PDIF helps your research, please cite the paper in *Research* (2026),
[doi:10.34133/research.1465](https://doi.org/10.34133/research.1465). See
{doc}`citing` for the BibTeX entry.

```{toctree}
:hidden:
:maxdepth: 2

getting-started/index
tutorials/index
user-guide/index
api/index
citing
```
