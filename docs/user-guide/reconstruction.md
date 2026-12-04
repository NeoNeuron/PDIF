# Reconstructing the network

{meth}`~pdif.pdif.CausalityEstimator.fetch_data` gives a PDIF value for every
ordered pair. This page covers turning those values into a network, and judging
how good the result is.

## Log-scale values

{func}`pdif.utils.match_features` prepares the data frame for the analysis. It
adds $\log_{10}$ columns for the main statistics, drops the self-pairs (whose
values are zero), and, if you give it a connectivity file, adds a `connection`
column with the ground truth (`1` for connected pairs).

| New column | From | Note |
|------------|------|------|
| `log-TE` | `TE` | $\log_{10}(2\,\mathrm{PDIF})$ |
| `log-MI` | `sum(MI)` | $\log_{10}(2\,\mathrm{MI})$ |
| `log-GC` | `GC` | |
| `log-CC` | `sum(CC2)` | |
| `log-dp` | `Delta_p` | $\log_{10}\lvert\Delta p\rvert$ |

The factor 2 puts PDIF and mutual information on the scale of $2\,I$, which is
the quantity that matches Granger causality and the squared correlation at
leading order.

## The blind threshold

On a log scale, the PDIF values of connected and unconnected pairs form two
modes ({doc}`method` explains why). {func}`pdif.utils.reconstruction_analysis_TE`
fits a two-component Gaussian mixture to `log-TE` and places the threshold where
the two weighted components cross. This step uses **no** ground truth.

```python
df_recon, df_fig = reconstruction_analysis_TE(data, nbins=60, algorithm="EM")
threshold = df_fig.loc["TE", "th_gauss"]       # in log10(2 PDIF)
df_recon["recon-gauss-TE"]                     # 1 = predicted connection
```

`algorithm="EM"` fits the mixture by expectation maximization on the values
themselves (scikit-learn's `GaussianMixture`); `algorithm="curve_fit"` fits a
double Gaussian to the histogram instead. EM is the more robust choice.

When the modes are unequal in size, the fit can be helped with initial values
`fit_p0 = [weight of the upper mode, mean of the lower mode, mean of the upper
mode, variance of the lower mode, variance of the upper mode]`.

## Results

`reconstruction_analysis_TE` returns two data frames.

`df_recon`
: The input rows with the predicted labels: `recon-gauss-TE` (blind threshold)
  and `recon-svm-TE` (threshold fitted on the ground truth, when given).

`df_fig`
: Summary statistics, one row per statistic (`"TE"`, and `"dp"` for the
  histogram of $\Delta p$). The main columns are:

| Column | Needs ground truth | Meaning |
|--------|-------------------|---------|
| `th_gauss` | no | blind threshold on `log-TE` |
| `log_norm_fit_pval` | no | mixture parameters, in the order of `fit_p0` |
| `auc_gauss` | no | ROC AUC predicted by the fitted mixture |
| `hist`, `edges` | no | histogram of `log-TE` |
| `acc_gauss`, `precision_gauss`, `recall_gauss`, `f1_gauss`, `fdr_gauss`, `confmat_gauss` | yes | scores of the blind threshold |
| `auc_svm` | yes | ROC AUC of `log-TE` against the ground truth |
| `pr_auc_gt` | yes | average precision against the ground truth |
| `th_svm`, `acc_svm`, ... | yes | the same scores for a threshold fitted with a linear SVM on the ground truth |
| `hist_conn`, `hist_disconn` | yes | histograms of connected and unconnected pairs |
| `roc_gt`, `pr_curve_gt` | yes | ROC and precision-recall curves |

:::{note}
Despite its name, `auc_svm` is the threshold-free ROC AUC of the PDIF values
against the ground truth. It does not depend on the SVM.
:::

`auc_gauss` is useful on real data: it estimates how separable the two modes
are, without the ground truth.

## Shuffled surrogates

To test whether a PDIF value could arise by chance, compare it with surrogate
data in which each node's binary train is shuffled in time. Shuffling keeps
every firing rate but destroys all temporal relations, so the surrogate PDIF
values show the estimation bias for your recording length and rates:

```python
null = CausalityEstimator(path, "mynet", N=N, T=T, dt=0.5, order=(1, 1),
                          delay=est.delay, shuffle=True)
df_null = null.fetch_data(new_run=True)
```

{doc}`../tutorials/04_significance_and_masks` uses these surrogates as a
significance threshold.

## Plotting

{func}`pdif.myplot.ReconstructionFigureTE` draws the ROC curve and the
histogram of `log-TE` from `df_fig`, as in the figures of the paper. The
tutorials build their figures with plain matplotlib so that you can adapt them.
