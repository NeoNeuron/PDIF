# Causality/

This directory builds `bin/calCausality`, the causality-estimation binary. It reads a spike-train file plus CLI
options (order, bin size `dt`, delay, Tmax/DT, thread count, optional mask file) and writes an
`N*N*(2*l+12+k)`-double output array — one row per ordered neuron pair `(y, x)` with `y` presynaptic and `x`
postsynaptic, where `k = order[0]` (order of x) and `l = order[1]` (order of y).

- `main.cpp` — CLI parsing, spike-train loading/binarization, output-file writing.
- `Run_model.cpp`/`.h` — spike-train reading (`read_data`) and per-pair joint-probability accumulation
  (`compute_p`), which builds `z := p(x, x-, y-)`.
- `Compute_Causality.cpp`/`.h` — turns `z` into the per-pair output row `s` (`compute_TE`, `compute_s`,
  `compute_GC_sum_DMI_NCC`, `compute_causality`).

## Output row layout (`s`)

`s` has `2*l + 12 + k` elements, indices `0` to `2*l+11+k`. If `pre_idx == post_idx` (auto-correlation pair), only
`s[1]`/`s[2]` are set and the rest stay zero.

| Index | Meaning | Computed in |
|---|---|---|
| `s[0]` | TE value: transfer entropy from y (pre) → x (post) | `compute_TE` |
| `s[1]` | index of the presynaptic neuron `y` | `compute_causality` |
| `s[2]` | index of the postsynaptic neuron `x` | `compute_causality` |
| `s[3]` | `p(x = 1)` — firing probability of the postsynaptic neuron | `compute_s` |
| `s[4]` | `p(y-[n] = 1)` — mean firing rate of the presynaptic neuron | `compute_s` |
| `s[5]` | `p0 = p(x = 1 \| x- = 0, y- = 0)` — baseline conditional firing probability with no recent pre/post spikes | `compute_s` |
| `s[6] … s[5+l]` | `dp_i` for `i = 1..l`: `p(x=1 \| x-=0, y-[l-i]=1) − p0` — delayed conditional-probability differences, one per lag of y's history | `compute_s` |
| `s[l+6]` | `Δp_m = p(x=1, y-=1) / (p(x=1)·p(y-=1)) − 1` — normalized correlation summed over all lags of y | `compute_s` |
| `s[l+7]` | `te_order5` — variance-weighted sum of squared conditional-probability differences (low-order approximation to TE); valid for `order_y = 1` | `compute_s` |
| `s[l+8]` | GC value: `log(aa/bb)`, the linear Granger-causality statistic (residual-variance ratio, y-restricted vs. full model) | `compute_GC_sum_DMI_NCC` |
| `s[l+9]` | sum of TDMI (time-delayed mutual information) over all delays | `compute_GC_sum_DMI_NCC` |
| `s[l+10]` | sum of TDCC² (time-delayed cross-correlation squared) over all delays | `compute_GC_sum_DMI_NCC` |
| `s[l+11]` | approximation for `2·sum(DMI)` | `compute_GC_sum_DMI_NCC` |
| `s[l+12] … s[l+11+k]` | `dpx_i` for `i = 1..k`: `p(x=1 \| x-[k-i]=1, y-=0) − p0` — delayed conditional-probability differences, one per lag of x's own history (mirrors the `dp_i` terms above, but for x's autoregressive history instead of y's) | `compute_s` |
| `s[l+12+k] … s[2l+11+k]` | `dpxy_i` for `i = 1..l`: `p(x=1 \| x-[k-1]=1, y-[l-i]=1) − p(x=1 \| x-[k-1]=1, y-=0)` — same delayed y-lag comparison as `dp_i`, but conditioned on x's own lag-1 history bit being active instead of quiescent (interaction between x's recent activity and y's delayed influence) | `compute_s` |

The Python-side canonical (de)serializer for this layout is `causal4.Causality.CausalityEstimator.fetch_data`
(column names: `TE, pre_id, post_id, px, py, p0, dp1..dpl, Delta_p, TE(l=5), GC, sum(MI), sum(CC2), 2sum(MI),
dpx1..dpxk, dpxy1..dpxyl`) — keep it in sync if this layout changes again.

### Backward compatibility

`fetch_data` infers which layout version a file was written with from its column count (`l+12` original,
`l+12+k` with `dpx` added, `2*l+12+k` current) and builds the matching column set — older files load fine, just
without the `dpx`/`dpxy` columns that didn't exist yet when they were generated. A width that matches none of the
three known versions raises `ValueError`.
