# Choosing parameters

An estimation is set by four parameters. Good defaults exist for all of them,
and the delay $\tau$ is chosen from the data.

| Parameter | Argument | Typical value | Role |
|-----------|----------|---------------|------|
| Bin width $\Delta t$ | `dt` | 0.5 ms for spiking neurons | time resolution of the binary trains |
| History lengths $(k, l)$ | `order=(k, l)` | `(1, 1)` | bins of target and source history |
| Time delay $\tau$ | `delay` | from {meth}`~pdif.pdif.CausalityEstimator.get_optimal_delay` | lag between source past and target |
| Recording length $T$ | `T` | as long as you have | amount of data used |

## Bin width `dt`

The event trains are binned at `dt`, and a bin is `1` if the node fired at least
once in it. Pick `dt` small enough that a node rarely fires twice in one bin
(below its refractory period for neurons) but not much smaller than the timing
precision of your events. For the spiking networks in the paper, `dt = 0.5` ms
works well. The delay is searched on a grid of multiples of `dt`.

## History lengths `order = (k, l)`

`k` is the number of past bins of the target and `l` of the source. Larger
orders capture slower interactions but multiply the number of joint states by 2
per bin, which needs more data. With the delay tuned, `l = 1` is enough in all
the networks of the paper; at `tau = 0` you would need `l >= 5` to cover the
same lag. Keep `order=(1, 1)` unless you have a reason not to.

## Time delay `tau`

Coupling takes time to act: a synaptic or conduction delay, or the time a
target takes to integrate its input. PDIF reads the source at
$x_{n-\tau}$ and the target at $y_{n+1}$, so the source bin sits $\tau + \Delta t$
before the target bin. The optimal $\tau$ is therefore one bin shorter than the
typical interaction lag.

{meth}`~pdif.pdif.CausalityEstimator.get_optimal_delay` runs the estimator for
every delay in a list, and picks the one with the largest delayed mutual
information averaged over all pairs (`mode=0`), or the mean over pairs of each
pair's best delay (`mode=1`). It caches every run, so you can reuse any of them:

```python
est.get_optimal_delay(np.arange(0, 5, 0.5))   # sets est.delay and returns it
df = est.fetch_data()                          # uses est.delay
df_2 = est.fetch_data(delay=2.0)               # any delay already computed
```

Use a grid in steps of `dt` that spans the plausible interaction lags. Each delay
costs one full estimation. {doc}`../tutorials/02_delay_selection` shows the
effect of the delay on accuracy.

## Recording length `T` and chunk size `DT`

The estimator uses the first `T` time units of the recording. It reads the
spike file in chunks of `DT` (default `1e3`) to bound memory; `T` should be a
whole multiple of `DT`.

How much data is enough depends on the firing rates and the coupling strength:
the PDIF of a connected pair scales as $S^2$, while the bias of the estimate of an
unconnected pair falls as $1/T$. Check that the histogram of $\log_{10}$ PDIF is
clearly bimodal; if the modes merge, use a longer recording.

## Threads

`n_thread` sets the number of OpenMP threads `calPDIF` uses to process pairs in
parallel. Set it to the number of physical cores.
