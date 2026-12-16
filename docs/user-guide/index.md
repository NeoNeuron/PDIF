# User guide

The user guide explains what PDIF computes and how to use the package on your
own recordings. If you want to see it working first, start with the
{doc}`../tutorials/index`.

::::{grid} 1 2 2 2
:gutter: 3

:::{grid-item-card} The method
:link: method
:link-type: doc

What pairwise delayed information flow is, and why pairwise estimates are
enough to recover direct connections.
:::

:::{grid-item-card} Data formats
:link: data-formats
:link-type: doc

Spike-train, voltage, connectivity and mask files, and where results are
written.
:::

:::{grid-item-card} Choosing parameters
:link: parameters
:link-type: doc

Bin width $\Delta t$, history lengths $(k, l)$, time delay $\tau$ and
recording length $T$.
:::

:::{grid-item-card} Reconstructing the network
:link: reconstruction
:link-type: doc

From PDIF values to an adjacency matrix: the blind mixture threshold,
shuffled surrogates, and accuracy metrics.
:::

:::{grid-item-card} Estimator output
:link: output
:link-type: doc

Every column that `calPDIF` writes, and how `fetch_data` names them.
:::

:::{grid-item-card} Command-line estimator
:link: cli
:link-type: doc

Running `calPDIF` directly, outside Python.
:::

::::

```{toctree}
:hidden:
:maxdepth: 2

method
data-formats
parameters
reconstruction
output
cli
```
