# Tutorials

Each tutorial is a Jupyter notebook that simulates a small network, so you can
run it on a laptop in a minute or two and check every result against the true
connectivity. The notebooks are in
[`docs/tutorials/`](https://github.com/NeoNeuron/PDIF/tree/main/docs/tutorials)
of the repository.
They need `pdif` installed with its compiled estimator
(see {doc}`../getting-started/installation`).

::::{grid} 1 2 2 2
:gutter: 3

:::{grid-item-card} 1. Reconstruct a spiking network
:link: 01_quickstart
:link-type: doc

The whole pipeline on a 20-node network: save spike trains, estimate PDIF,
threshold blindly, compare with the ground truth.
:::

:::{grid-item-card} 2. Choosing the time delay
:link: 02_delay_selection
:link-type: doc

Pick $\tau$ from the data with `get_optimal_delay`, and see why a tuned delay
beats a long history.
:::

:::{grid-item-card} 3. From continuous signals to spikes
:link: 03_continuous_signals
:link-type: doc

Binarize membrane potentials of an integrate-and-fire network, and test the
reconstruction under measurement noise.
:::

:::{grid-item-card} 4. Significance testing and masks
:link: 04_significance_and_masks
:link-type: doc

Shuffled surrogates as a significance threshold, and masks that estimate only
the pairs you need.
:::

::::

## Large benchmark networks

The repository's
[`tutorial.ipynb`](https://github.com/NeoNeuron/PDIF/blob/main/tutorial.ipynb)
applies the same pipeline to the 100-node recurrent and Hodgkin–Huxley
networks of the paper. Their simulators, data and figure scripts are in
[pdif-net-recon](https://github.com/NeoNeuron/pdif-net-recon).

```{toctree}
:hidden:
:maxdepth: 1

01_quickstart
02_delay_selection
03_continuous_signals
04_significance_and_masks
```
