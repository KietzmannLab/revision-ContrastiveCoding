"""Save the statistics behind Fig. 4 as CSV tables.

``04_encoding_plots.py`` only draws the significant paired t-tests (contrastive vs. each
alternative model, across subjects) and ``08_encoding_permutation.py`` writes its
single-subject permutation tests in a raw format. This script writes:

- ``Figure4-Encoding/encoding-best-layers-ttests.csv``: the t-tests of
  ``plot_best_layer_bars`` / ``plot_best_layer_violins`` with t, df, p, Cohen's d_z,
  descriptives and the Bonferroni correction, per metric, ROI and alternative model.
- ``Figure4-Permutation/permutation-tests-summary.csv``: the per-subject permutation tests
  of 08 with readable model names, Bonferroni-adjusted p and the number of significant
  subjects per comparison. Requires ``08_encoding_permutation.py test``.

All of the dataset's ROIs are included (the Bonferroni count covers all of them);
``in_figure`` marks the example ROIs of the paper-style figures.
"""

import argparse
import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from dnffa import config, datasets  # noqa: E402

plots = importlib.import_module('04_encoding_plots')
perm = importlib.import_module('08_encoding_permutation')

METRICS = ['veUnivar', 'veRSA']


def label(model):
    return plots.PAPER_MODEL_LABELS[model].replace('\n', ' ')


def ttest_table(df_max, ds):
    n_tests = round(0.05 / plots.bonferroni_alpha(ds.rois))
    alpha = plots.bonferroni_alpha(ds.rois)
    rows = []
    for metric in METRICS:
        df = df_max[metric]
        for roi in ds.rois:
            df_roi = df[df['ROI'] == roi]
            models = perm.models_for(roi)
            ref = plots.best_layer_scores(df_roi, roi, models[0], ds.roi_domain, metric)
            for model in models[1:]:
                alt = plots.best_layer_scores(df_roi, roi, model, ds.roi_domain, metric)
                diff = ref - alt
                n = len(diff)
                t, p = stats.ttest_rel(ref, alt)  # as pairwise_ttest_with_first
                sem = stats.sem(diff)
                ci = stats.t.ppf(0.975, n - 1) * sem
                rows.append({'metric': metric, 'figure': plots.PAPER_METRIC_TITLES[metric], 'ROI': roi,
                             'in_figure': roi in plots.EXAMPLE_ROIS,
                             'model_a': label(models[0]), 'model_b': label(model), 'n_subjects': n,
                             'mean_a': ref.mean(), 'sd_a': ref.std(ddof=1),
                             'mean_b': alt.mean(), 'sd_b': alt.std(ddof=1),
                             'mean_diff': diff.mean(), 'sd_diff': diff.std(ddof=1),
                             'ci95_low': diff.mean() - ci, 'ci95_high': diff.mean() + ci,
                             't': t, 'df': n - 1, 'p': p, 'cohens_dz': diff.mean() / diff.std(ddof=1),
                             'n_tests': n_tests, 'alpha_bonferroni': alpha, 'p_bonferroni': min(p * n_tests, 1.0),
                             'significant': p < alpha})
    return pd.DataFrame(rows)


def permutation_table(results, ds):
    n_tests = round(0.05 / results['alpha_bonferroni'].iloc[0])
    n_subj = results['subj'].nunique()
    df = pd.DataFrame({
        'metric': results['metric'],
        'figure': results['metric'].map(plots.PAPER_METRIC_TITLES),
        'ROI': results['ROI'],
        'in_figure': results['ROI'].isin(plots.EXAMPLE_ROIS),
        'subject': results['subj'],
        'model_a': results['model_a'].map(label),
        'model_b': results['model_b'].map(label),
        'layer_a': results['layer_a'], 'domain_a': results['domain_a'],
        'layer_b': results['layer_b'], 'domain_b': results['domain_b'],
        'r_a': results['r_a'], 'r_b': results['r_b'], 'diff': results['diff'],
        'null_95': results['null_95'], 'p': results['p'], 'n_perm': results['n_perm'],
        'n_tests': n_tests, 'alpha_bonferroni': results['alpha_bonferroni'],
        'p_bonferroni': np.minimum(results['p'] * n_tests, 1.0),
        'significant': results['significant'],
    })
    n_sig = df.groupby(['metric', 'ROI', 'model_b'])['significant'].transform('sum')
    df['n_significant_subjects'] = n_sig.astype(int).astype(str) + f'/{n_subj}'

    # metric, then ROI and model in the figures' order
    df['_roi'] = df['ROI'].map({roi: i for i, roi in enumerate(ds.rois)})
    df['_model'] = results['model_b'].map({m: i for i, m in enumerate(plots.PAPER_MODEL_ORDER)})
    df['_metric'] = df['metric'].map({m: i for i, m in enumerate(METRICS)})
    return (df.sort_values(['_metric', '_roi', '_model', 'subject'])
            .drop(columns=['_roi', '_model', '_metric']).reset_index(drop=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    datasets.add_arguments(parser, rois_and_subjects=False)
    args = parser.parse_args()
    ds = datasets.from_args(parser, args)

    combined_df = plots.load_encoding_results([ds.analysis_dir(config.ENCODING_SUBDIR)], plots.MODEL_NAMES,
                                              ds.rois, ds.subjects)
    df_max = {metric: plots.find_max_score_layers(combined_df, metric) for metric in METRICS}
    ttests = ttest_table(df_max, ds)
    ttest_fn = ds.figure_dir('Figure4-Encoding') / 'encoding-best-layers-ttests.csv'
    ttests.to_csv(ttest_fn, index=False)
    with pd.option_context('display.width', 200, 'display.float_format', '{:.4g}'.format):
        print(ttests[ttests['in_figure']][['metric', 'ROI', 'model_b', 'mean_a', 'mean_b', 't', 'df', 'p',
                                           'significant']].to_string(index=False))
    print('wrote', ttest_fn)

    results_fn = ds.analysis_dir(perm.PERMUTATION_SUBDIR) / perm.RESULTS_FN
    if not results_fn.exists():
        print(results_fn, 'not found; run 08_encoding_permutation.py test first')
        return
    perm_fn = ds.figure_dir('Figure4-Permutation') / 'permutation-tests-summary.csv'
    permutation_table(pd.read_csv(results_fn), ds).to_csv(perm_fn, index=False)
    print('wrote', perm_fn)


if __name__ == '__main__':
    main()
