# Data formats

All inputs of one recording live in one folder, the `path` you pass to
{class}`~pdif.pdif.CausalityEstimator`. File names follow fixed patterns, because
the estimator finds files by name. Times can be in any unit, as long as `T`,
`dt`, `delay` and the refractory period use the same one; the examples use
milliseconds.

## Spike trains

`<name>_spike_train.dat` (or `.npy`) holds every event of the recording as
`float64` pairs `(time, node index)`:

| time | node |
|------|------|
| 0.5  | 3    |
| 1.0  | 17   |
| 1.0  | 4    |
| ...  | ...  |

- Node indices run from `0` to `N - 1`.
- Rows must be **sorted by time**: the estimator streams the file in time order.
- `.dat` is the raw array written with `numpy.ndarray.tofile`; `.npy` is the same
  `(n_events, 2)` `float64` array saved with {func}`numpy.save`.

You pass `<name>` (or the full file name; the `_spike_train` suffix is stripped)
to {class}`~pdif.pdif.CausalityEstimator` as `spk_fname`. To write the file from a
boolean raster `spikes` of shape `(n_steps, N)` sampled every `dt`:

```python
import numpy as np

t_idx, node = np.nonzero(spikes)          # np.nonzero returns time-sorted rows
events = np.column_stack([t_idx * dt, node]).astype(np.float64)
events.tofile(path / "mynet_spike_train.dat")
```

{func}`pdif.utils.prepare_save_spikes` does the same for BrainPy-style rasters.

## Continuous signals

`<name>_voltage.npy` (or `.dat`) holds sampled continuous activity, one row per
time step, with the time in the first column:

| time         | node 0              | node 1              | ... | node N-1              |
|--------------|---------------------|---------------------|-----|-----------------------|
| $0$          | $x_0(0)$            | $x_1(0)$            | ... | $x_{N-1}(0)$          |
| $\Delta t$   | $x_0(\Delta t)$     | $x_1(\Delta t)$     | ... | $x_{N-1}(\Delta t)$   |
| $2\Delta t$  | $x_0(2\Delta t)$    | $x_1(2\Delta t)$    | ... | $x_{N-1}(2\Delta t)$  |

The array has shape `(T / dt, N + 1)` and `float64` values. The sampling step is
read from the first two time stamps.

{func}`pdif.utils.binarize` turns it into a spike-train file in the same folder,
named `<prefix>[_<sfx>]_th=<threshold>ref=<ref>_spike_train.dat`, where
`<prefix>` is the part of the input name before its first underscore. Choose
recording names without underscores so that different recordings do not
collide. It reads the voltage file in chunks, so recordings larger than memory
are fine.

## Ground-truth connectivity

To score a reconstruction, {func}`pdif.utils.match_features` reads the true
connectivity from `conn_file`. It accepts:

- a dense `(N, N)` `.npy` matrix where entry `[i, j]` is nonzero if node `i`
  connects **to** node `j` (rows are sources, columns are targets);
- a sparse `.npy` edge list of shape `(2, M)` or `(M, 2)` holding
  `(source, target)` pairs;
- a `.dat` file with a dense `N * N` matrix, optionally followed by an `N * N`
  weight matrix, or a sparse `(2, M)` edge list (`(3, M)` with weights when
  `weight_on=True`).

## Mask files

A mask restricts the estimation to a subset of ordered pairs, which saves time
when you only need a subnetwork. It is a `.npy` array of shape `(2, M)`: row 0
holds the source indices and row 1 the target indices. `float64`, `float32`,
`int64` and `int32` are accepted. Put the mask in the recording folder and pass
its file name as `mask_file`:

```python
pairs = np.array([[0, 0, 5],     # sources
                  [1, 2, 7]])    # targets
np.save(path / "subnet.npy", pairs)
est = CausalityEstimator(path, "mynet", N=100, T=1e7, mask_file="subnet.npy")
```

The mask name becomes part of the output file name, so runs over different
masks of the same recording never overwrite each other.

## Results

Each estimation writes into `<path>/causality_data/`:

```text
TGIC2.0-K=1_1bin=0.50delay=1.50T=1.00e+06-mynet.npy   # results, one row per pair
TGIC2.0-K=1_1bin=0.50delay=1.50T=1.00e+06-mynet.log   # calPDIF log with timings
```

The name records the order `(k, l)`, the bin width, the delay, `T`, the mask (if
any) and `_shuffle` for surrogate runs. Before running `calPDIF`, the estimator
looks for a file with the same settings and reuses it, so repeated calls are
free. Delete the file, or call `pdif.pdif.run(..., force_regen=True)`, to
recompute. {class}`~pdif.pdif.CausalityFileName` parses these names back into
their settings.
