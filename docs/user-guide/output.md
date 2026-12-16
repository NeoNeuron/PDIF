# Estimator output

`calPDIF` writes one row of $2l + 12 + k$ numbers per ordered pair, and
{meth}`~pdif.pdif.CausalityEstimator.fetch_data` loads it into a
{class}`pandas.DataFrame` with the columns below. Here `x` is the target
(`post_id`) and `y` the source (`pre_id`); $x^-$ and $y^-$ are their past bins
at the chosen order and delay.

| Column | Meaning |
|--------|---------|
| `TE` | PDIF, the delayed transfer entropy from `pre_id` to `post_id` |
| `pre_id` | index of the source node `y` |
| `post_id` | index of the target node `x` |
| `px` | $p(x = 1)$, firing probability of the target per bin |
| `py` | $p(y^- = 1)$, firing probability of the source per bin |
| `p0` | $p(x=1 \mid x^-=0, y^-=0)$, baseline firing probability of the target |
| `dp1` ... `dp{l}` | $p(x=1 \mid x^-=0, y^-_{[l-i]}=1) - p_0$, effect of each lag of the source |
| `Delta_p` | $p(x=1, y^-=1) / \big(p(x=1)\,p(y^-=1)\big) - 1$, normalized correlation |
| `TE(l=5)` | low-order approximation of TE from the $\Delta p$ terms (valid for $l = 1$) |
| `GC` | linear Granger causality, $\log$ of the residual-variance ratio |
| `sum(MI)` | delayed mutual information, summed over the lags of the source |
| `sum(CC2)` | squared delayed cross-correlation, summed over the lags of the source |
| `2sum(MI)` | approximation of $2\,\sum \mathrm{MI}$ from the correlation |
| `dpx1` ... `dpx{k}` | $p(x=1 \mid x^-_{[k-i]}=1, y^-=0) - p_0$, effect of each lag of the target's own past |
| `dpxy1` ... `dpxy{l}` | $p(x=1 \mid x^-_{[k-1]}=1, y^-_{[l-i]}=1) - p(x=1 \mid x^-_{[k-1]}=1, y^-=0)$, effect of the source when the target was just active |

Self-pairs (`pre_id == post_id`) are present with all statistics set to zero;
{func}`pdif.utils.match_features` removes them.

## Older files

Files written by older builds of `calPDIF` have $l + 12$ columns and lack the
`dpx` and `dpxy` columns. `fetch_data` recognizes them by their width and loads
them with the shorter set of columns. Old `.dat` results are converted to `.npy`
the first time they are loaded.

The layout is defined in `source/compute_causality.cpp`; the
[`source/README.md`](https://github.com/NeoNeuron/PDIF/blob/main/source/README.md)
in the repository documents it index by index.
