"""Compare the replicated Fig. 4 encoding results with the original paper's.

The original per-subject x ROI x layer results are on the paper's Dataverse
(``3-Encoding.zip``, file 10261724) in the same CSV layout that ``03_encoding.py`` writes.
Both runs are summarized as in ``04_encoding_plots.py``: the test-set score at the layer
selected on the validation set, using the ROI's matched-domain units for the Barlow Twins
models.

The original is NSD (8 subjects). With ``--dataset laion`` the subjects and test images
differ, so the runs are compared as distributions over subjects (mean, sd, Welch t-test),
together with each run's own contrastive-vs-alternative paired t-tests. With
``--dataset nsd``, the per-subject scores of the two runs are also compared directly.

Bonferroni: 04 corrects over the tests of 4-Encoding-Plots.ipynb (NSD: 36). The published
Fig. 4 used 58 (4-Encoding-Plots-Revision.ipynb, which also counted IPCL and supervised);
only that count gives the paper's "31 of 33" (univariate) and "29 of 33" (RDM). Both are
reported for the original. The original noise ceilings are not on Dataverse, so none are drawn.

Writes three CSVs (per-subject best-layer scores, run comparison per metric x ROI x model,
paired t-tests per run) and, per metric, a figure of best-layer scores of both runs and
one of the contrastive model's layer profiles.
"""

import argparse
import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from scipy import stats  # noqa: E402

from dnffa import config, datasets  # noqa: E402
from dnffa.plotting import despine, plt, save  # noqa: E402

plots = importlib.import_module('04_encoding_plots')

METRICS = ['veUnivar', 'veRSA']
RUNS = ['original', 'replication']
PAPER_N_TESTS = 58  # (3 * 6) + (8 * 5)
CONTRASTIVE = 'alexnet-barlow-twins'


def label(model):
    return plots.PAPER_MODEL_LABELS[model].replace('\n', ' ')


def models_for(roi):
    """Fig. 4 models of an ROI in the published order; the contrastive model first."""
    colors = plots.MODEL_COLORS['face' if plots.is_face_roi(roi) else 'non-face']
    return [m for m in plots.PAPER_MODEL_ORDER if m in colors]


def model_color(model, roi, roi_domain):
    if model == CONTRASTIVE:
        return config.DOMAIN_COLORS[roi_domain[roi]]
    return plots.MODEL_COLORS['face'][model]


def matched_units(df, roi, model, roi_domain):
    """Rows of one model in one ROI; Barlow Twins models use the ROI's matching domain units (as best_layer_scores)."""
    sel = (df['ROI'] == roi) & (df['model_name'] == model)
    if 'barlow-twins' in model:
        sel &= df['domain'] == roi_domain[roi]
    return df[sel]


def best_layer_table(combined_df, ds, run):
    """Per-subject test score at the val-selected layer, one row per metric x ROI x model x subject."""
    parts = []
    for metric in METRICS:
        df_max = plots.find_max_score_layers(combined_df, metric)
        for roi in ds.rois:
            for model in models_for(roi):
                d = matched_units(df_max, roi, model, ds.roi_domain)
                parts.append(pd.DataFrame({'run': run, 'metric': metric, 'ROI': roi, 'model': model,
                                           'subj': d['subj'].values, 'layer': d['layer'].values,
                                           'score': d[metric].values}))
    best = pd.concat(parts, ignore_index=True)
    n_missing = int((best['score'] == -999).sum())  # find_max_score_layers fills NaN scores with -999
    if n_missing:
        print(f'warning: {run} has {n_missing} best-layer scores that are NaN (-999)')
    return best


def compare_runs(best):
    rows = []
    for (metric, roi, model), g in best.groupby(['metric', 'ROI', 'model'], sort=False):
        scores = {run: g[g['run'] == run].set_index('subj')['score'] for run in RUNS}
        a, b = scores['original'], scores['replication']
        if a.empty or b.empty:
            continue
        row = {'metric': metric, 'ROI': roi, 'model': label(model)}
        for run, s in scores.items():
            row.update({f'n_{run}': len(s), f'mean_{run}': s.mean(), f'sd_{run}': s.std(ddof=1)})
        row['mean_diff'] = b.mean() - a.mean()
        row['welch_p'] = stats.ttest_ind(a, b, equal_var=False).pvalue if min(len(a), len(b)) > 1 else np.nan
        shared = a.index.intersection(b.index)
        row['n_same_subjects'] = len(shared)
        row['max_abs_diff_same_subjects'] = (b[shared] - a[shared]).abs().max() if len(shared) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def contrastive_ttests(best, run_ds):
    """Paired t-tests over subjects, contrastive vs. each other model, per run (as 04)."""
    rows = []
    for (run, metric, roi), g in best.groupby(['run', 'metric', 'ROI'], sort=False):
        alpha = plots.bonferroni_alpha(run_ds[run].rois)
        scores = {m: s.set_index('subj')['score'] for m, s in g.groupby('model', sort=False)}
        for model in models_for(roi)[1:]:
            pair = pd.concat([scores[CONTRASTIVE], scores[model]], axis=1, join='inner')
            t, p = stats.ttest_rel(pair.iloc[:, 0], pair.iloc[:, 1])
            row = {'run': run, 'metric': metric, 'ROI': roi, 'model_b': label(model), 'n_subjects': len(pair),
                   'mean_diff': (pair.iloc[:, 0] - pair.iloc[:, 1]).mean(), 't': t, 'p': p,
                   'n_tests': round(0.05 / alpha), 'significant': (p < alpha) and t > 0}
            if run == 'original':
                row['significant_paper'] = (p < 0.05 / PAPER_N_TESTS) and t > 0
            rows.append(row)
    return pd.DataFrame(rows)


def print_summary(comparison, ttests, run_ds):
    print('contrastive > model b, Bonferroni-significant tests (untrained / GistPC / Gabor | face-trained):')
    low_level = ~ttests['model_b'].str.startswith('Face')
    for run in RUNS:
        tt = ttests[ttests['run'] == run]
        columns = [('significant', f'04, {round(tt["n_tests"].iloc[0])} tests')]
        if run == 'original':
            columns.append(('significant_paper', f'paper, {PAPER_N_TESTS} tests'))
        for col, desc in columns:
            for metric in METRICS:
                m = tt['metric'] == metric
                low, face = tt[m & low_level[tt.index]], tt[m & ~low_level[tt.index]]
                # astype: the column is object dtype (absent for the replication), where bools sum as logical or
                print(f'  {run} ({run_ds[run].name}, {desc}) {metric:8s}: {low[col].astype(bool).sum()} of {len(low)}'
                      f' | {face[col].astype(bool).sum()} of {len(face)}')
    print('  paper: 31 of 33 (univariate) and 29 of 33 (RDM) | all face-trained comparisons\n')

    for metric in METRICS:
        print(f'{metric}, mean best-layer r (original vs. replication):')
        c = comparison[comparison['metric'] == metric].drop(columns='metric')
        with pd.option_context('display.width', 200, 'display.max_rows', None, 'display.float_format', '{:.3f}'.format):
            print(c.to_string(index=False))
        print()


def plot_best_layers(best, rois, roi_domain, run_names, path, metric):
    """Fig. 4-style bars: per ROI and model, original (light) and replication (solid), subject dots."""
    rng = np.random.default_rng(0)
    best = best[best['metric'] == metric]
    widths = [len(models_for(roi)) for roi in rois]
    fig, axs = plt.subplots(1, len(rois), figsize=(0.6 * sum(widths) + 1, 5), sharey=True,
                            gridspec_kw={'width_ratios': widths})
    for ax, roi in zip(np.atleast_1d(axs), rois):
        models = models_for(roi)
        for i, model in enumerate(models):
            color = model_color(model, roi, roi_domain)
            for offset, run, alpha in [(-0.2, 'original', 0.35), (0.2, 'replication', 1)]:
                data = best[(best['ROI'] == roi) & (best['model'] == model) & (best['run'] == run)]['score'].values
                ax.bar(i + offset, np.nanmean(data), width=0.38, color=color, alpha=alpha, zorder=2)
                ax.scatter(i + offset + rng.uniform(-0.06, 0.06, len(data)), data, s=8, color='dimgray', zorder=3)
        ax.hlines(np.arange(0.2, 1.01, 0.2), -0.5, len(models) - 0.5, 'k', linewidth=0.5, zorder=1)
        ax.hlines(0, -0.5, len(models) - 0.5, 'k', linewidth=1, zorder=1)
        ax.set_title(roi, fontsize=16)
        ax.set_xlim(-0.6, len(models) - 0.4)
        ax.set_xticks(range(len(models)))
        ax.set_xticklabels([plots.PAPER_MODEL_LABELS[m] for m in models], rotation=45, ha='right', fontsize=12)
        ax.tick_params(length=0, labelsize=12)
        despine(ax)
    first = np.atleast_1d(axs)[0]
    first.set_ylabel('Model-brain correlation (r)', fontsize=14)
    first.legend(handles=[Patch(color='gray', alpha=0.35, label=f'original ({run_names["original"]})'),
                          Patch(color='gray', label=f'replication ({run_names["replication"]})')],
                 loc='upper right', fontsize=10, frameon=False)
    fig.suptitle(plots.PAPER_METRIC_TITLES[metric], fontsize=18, x=0.02, ha='left')
    plt.tight_layout()
    save(path)


def plot_layer_profiles(combined, rois, roi_domain, run_names, path, metric):
    """Contrastive matched-domain units: test score per layer, mean +- SEM over subjects, both runs."""
    layers = plots.LAYERS
    x = np.arange(len(layers))
    fig, axs = plt.subplots(1, len(rois), figsize=(5 * len(rois), 5), sharey=True)
    for ax, roi in zip(np.atleast_1d(axs), rois):
        color = config.DOMAIN_COLORS[roi_domain[roi]]
        for run, style in [('original', '-'), ('replication', '--')]:
            df = combined[run]
            d = matched_units(df[df['partition'] == 'test'], roi, CONTRASTIVE, roi_domain)
            g = d.groupby('layer')[metric].agg(['mean', 'sem']).reindex(layers)
            ax.plot(x, g['mean'], color=color, linestyle=style, linewidth=2, label=f'{run} ({run_names[run]})')
            ax.fill_between(x, g['mean'] - g['sem'], g['mean'] + g['sem'], color=color,
                            alpha=0.2 if style == '-' else 0.1)
        ax.axhline(0, color='k', linewidth=1)
        ax.set_title(roi, fontsize=16)
        ax.set_xticks(x)
        ax.set_xticklabels(layers, rotation=90, fontsize=8)
        ax.grid(True)
        despine(ax)
    first = np.atleast_1d(axs)[0]
    first.set_ylabel(f'{metric} (test)', fontsize=14)
    first.legend(fontsize=10, frameon=False)
    fig.suptitle(f'Contrastive model, matched-domain units: {plots.PAPER_METRIC_TITLES[metric]}', fontsize=16)
    plt.tight_layout()
    save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    datasets.add_arguments(parser, rois_and_subjects=False)
    parser.add_argument('--original', type=Path, default=config.ANALYSIS_DIR / 'original_encoding',
                        help='unzipped 3-Encoding folder from the Dataverse')
    parser.add_argument('--replication', type=Path, default=None,
                        help="default: the dataset's 03 output folder")
    args = parser.parse_args()
    ds = datasets.from_args(parser, args)

    run_ds = {'original': datasets.get('nsd'), 'replication': ds}
    run_names = {'original': 'NSD, paper', 'replication': f'{ds.name.upper()}, ours'}
    loaddirs = {'original': args.original,
                'replication': args.replication or config.ANALYSIS_DIR / ds.subdir(config.ENCODING_SUBDIR)}
    for run, loaddir in loaddirs.items():
        if not loaddir.is_dir():
            raise SystemExit(f'{run}: {loaddir} does not exist')

    combined = {run: plots.load_encoding_results([loaddirs[run]], plots.MODEL_NAMES, run_ds[run].rois,
                                                 run_ds[run].subjects)
                for run in RUNS}
    best = pd.concat([best_layer_table(combined[run], run_ds[run], run) for run in RUNS], ignore_index=True)
    comparison = compare_runs(best)
    ttests = contrastive_ttests(best, run_ds)
    print_summary(comparison, ttests, run_ds)

    outdir = ds.analysis_dir('encoding_comparison')
    figdir = ds.figure_dir('Encoding-Comparison')
    written = []
    for name, df in [('best-layer-scores', best), ('run-comparison', comparison), ('contrastive-ttests', ttests)]:
        written.append(outdir / f'{name}.csv')
        df.to_csv(written[-1], index=False)

    shared_rois = [roi for roi in ds.rois if roi in run_ds['original'].rois]
    roi_domain = {roi: ds.roi_domain[roi] for roi in shared_rois}
    for metric in METRICS:
        written.append(figdir / f'best-layers-{metric}.png')
        plot_best_layers(best, shared_rois, roi_domain, run_names, written[-1], metric)
        written.append(figdir / f'layer-profiles-{metric}.png')
        plot_layer_profiles(combined, shared_rois, roi_domain, run_names, written[-1], metric)
    print('\n'.join(f'wrote {path}' for path in written))


if __name__ == '__main__':
    main()
