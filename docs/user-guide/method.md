# The method

PDIF reconstructs which nodes of a network drive which, using only recorded
activity. It is model-free: it does not assume a form for the dynamics. Its
key property is that it only ever looks at **two nodes at a time**, yet
recovers *direct* connections. This page summarizes the ideas; the paper gives
the derivations.

## The curse of dimensionality

To tell a direct link $X \to Y$ from one relayed through other nodes, conditional
transfer entropy conditions on the histories of every other node. Even for binary
activity with history length $k$ per node, that joint distribution has
$2^{Nk+1}$ states, and the recording needed to sample it grows just as fast. For
$N = 100$ nodes this is far beyond any recording.

## Pairwise delayed information flow

PDIF drops the conditioning on other nodes and instead adds a **time delay**. For
the binarized activity of a source $X$ and a target $Y$, it measures how much the
past of $X$, taken at delay $\tau$, adds to predicting the next state of $Y$
beyond $Y$'s own past:

$$
I_{X\to Y}(k,l,\tau)=\sum_{y_{n+1},\,y_n^{(k)},\,x_{n-\tau}^{(l)}}
p\!\left(y_{n+1},y_n^{(k)},x_{n-\tau}^{(l)}\right)
\log\frac{p\!\left(y_{n+1}\mid y_n^{(k)},x_{n-\tau}^{(l)}\right)}
         {p\!\left(y_{n+1}\mid y_n^{(k)}\right)}
$$

Here $y_n^{(k)} = [y_n,\dots,y_{n-k+1}]$ and
$x_{n-\tau}^{(l)} = [x_{n-\tau},\dots,x_{n-\tau-l+1}]$ are the past states of the
target and the source, and $k$ and $l$ are their history lengths. No other node
enters the estimate, so the joint distribution has only $2^{k+l+1}$ states
($2^3 = 8$ for $k = l = 1$), whatever the size of the network.

:::{note}
In the code, the source is called `pre` (or `y`) and the target `post` (or `x`).
The `TE` column of {meth}`~pdif.pdif.CausalityEstimator.fetch_data` is
$I_{\text{pre}\to\text{post}}$.
:::

## Why pairwise is enough

Two results, derived under weak coupling, make pairwise inference work.

**A quadratic law.** Write
$\Delta p_{a,b} = p(y_{n+1}=1 \mid a, b) - p(y_{n+1}=1 \mid a, 0)$ for the change
in the target's firing probability when the source's past is active. PDIF is
quadratic in $\Delta p_{a,b}$, and $\Delta p_{a,b}$ is linear in the coupling
strength $S$ at leading order, so

$$
I_{X\to Y} \propto S^2 .
$$

PDIF therefore has a quantitative relation to the strength of a connection, not
only to its presence.

**Indirect paths drop out.** For a chain $X \to Y \to Z$, the unconnected pair
obeys
$\Delta p^{X\to Z}_{a,b} = O\!\left(\Delta p^{X\to Y}_{a,b}\,\Delta p^{Y\to Z}_{a,b}\right)$,
and likewise for a common driver $Y \leftarrow X \to Z$. Since
$|\Delta p| \ll 1$, the PDIF of an indirect pair is smaller than that of a direct
pair by a further factor of $\Delta p^2$. On a log scale the PDIF values of
connected and unconnected pairs form two separate modes, and a threshold
between them recovers the network.

## The pipeline

```{image} ../_static/pipeline.jpg
:alt: PDIF pipeline
:class: pdif-figure
```

1. **Binarize** the activity of each node into an event train with bin width
   $\Delta t$ ({func}`pdif.utils.binarize` for continuous signals).
2. **Choose the delay** $\tau$ that maximizes the delayed mutual information
   ({meth}`~pdif.pdif.CausalityEstimator.get_optimal_delay`). With the right
   delay, a history of $l = 1$ bin for the source is enough.
3. **Estimate** $I_{X\to Y}(k,l,\tau)$ for every ordered pair with the C++
   estimator ({meth}`~pdif.pdif.CausalityEstimator.fetch_data`).
4. **Threshold** $\log_{10} I$ between its two modes with a Gaussian mixture
   ({func}`pdif.utils.reconstruction_analysis_TE`).

## Other statistics

For every pair, the estimator also returns the delayed mutual information, the
squared cross-correlation, linear Granger causality and the conditional
probability differences $\Delta p$ from the same joint counts, so you can compare
measures at no extra cost. {doc}`output` lists them.
