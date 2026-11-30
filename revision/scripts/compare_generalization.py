"""Compare the generalization results (09) with the replication and the original paper's Fig. 4.

Conditions, in plot order:

  original     the paper's NSD encoding results (Dataverse ``3-Encoding.zip``, see compare_encoding.py)
  replication  our LAION run of 03 / 07
  tau, clusters, ood-<type>, random
               09's generalization tests on the LAION splits (clusters / random: mean of the 5 folds)

Every condition is summarized as in 04: the test score at the layer selected on the validation
images, using the ROI's matched-domain units for the Barlow Twins models. The original has other
subjects and images (NSD, 8 subjects), so it is compared as a distribution over subjects (Welch
t-test); the replication and the generalization tests share the 5 LAION subjects and are compared
per subject (paired t-test vs. the replication).

The question is whether the contrastive model's advantage holds outside the replication's image
sets, so the script also reports, per condition, the paired t-tests across subjects (contrastive
vs. each alternative, as 04; Bonferroni over the dataset's ROIs: 36 tests for NSD, 30 for LAION)
and the number of subjects whose single-subject permutation test is significant (08 for the
replication, 09 ``test`` for the generalization methods; not available for the original).

Writes, to ``analysis_outputs/generalization_comparison-laion``:
  best-layer-scores.csv       one row per condition, metric, ROI, model and subject
  condition-comparison.csv    mean / sd per condition and its difference from the replication
                              (paired t-test) and from the original (Welch t-test)
  contrastive-ttests.csv      paired t-tests contrastive vs. each alternative, per condition
  permutation-counts.csv      subjects with a significant permutation test, per condition

and, per metric, to ``figure_outputs/Generalization-Comparison-laion``:
  best-layers-<metric>.png         best-layer scores of every condition, subject dots
  contrastive-advantage-<metric>.png
                                   r(contrastive) - r(alternative) per condition, mean +- SEM;
                                   filled markers: significant group t-test
  layer-profiles-<metric>.png      the contrastive model's test score per layer
  significance-overview.png        both metrics: permutation counts (cells) and group t-tests (*)

Requires 09's ``fit`` stage for the generalization splits (incomplete splits are skipped with a
warning), 03 / 07's LAION outputs and the original encoding CSVs. Permutation counts and the
significance overview also need 08 ``test`` and 09 ``test``.
"""

import argparse
import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from scipy import stats  # noqa: E402

from dnffa import config, datasets  # noqa: E402
from dnffa.plotting import despine, plt, save  # noqa: E402

plots = importlib.import_module('04_encoding_plots')
perm = importlib.import_module('08_encoding_permutation')
gen = importlib.import_module('09_generalization')
ce = importlib.import_module('compare_encoding')

METRICS = ce.METRICS
CONTRASTIVE = ce.CONTRASTIVE
REFERENCES = ['original', 'replication']
# references in grays, generalization methods in the first categorical slots (fixed order)
REFERENCE_COLORS = {'original': '#b4b4b4', 'replication': '#4d4d4d'}
METHOD_COLORS = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647']
N_COLS = 3


def condition_colors(conditions):
    methods = [c for c in conditions if c not in REFERENCES]
    return {**REFERENCE_COLORS, **dict(zip(methods, METHOD_COLORS))}


def condition_label(condition, run_names):
    if condition in run_names:
        return f'{condition} ({run_names[condition]})'
    short = {'tau': 'tau split', 'clusters': 'held-out clusters', 'random': 'random 5-fold'}
    return short.get(condition, gen.method_title(condition))


def panel_grid(n_panels, width, height):
    n_rows = int(np.ceil(n_panels / N_COLS))
    fig, axs = plt.subplots(n_rows, N_COLS, figsize=(width * N_COLS, height * n_rows), squeeze=False)
    for ax in axs.flat[n_panels:]:
        ax.set_visible(False)
    return fig, axs.flat


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def complete_splits(results_dir, subjects, rois):
    """09 splits whose fits exist for every subject, ROI and model."""
    done = []
    for split in gen.SPLITS:
        missing = [1 for s in subjects for r in rois for m in gen.MODEL_NAMES
                   if not gen.results_path(results_dir, s, r, split, m).exists()]
        if not missing:
            done.append(split)
        elif len(missing) < len(subjects) * len(rois) * len(gen.MODEL_NAMES):
            print(f'warning: split {split} is missing {len(missing)} fit results; skipped')
    return done


def generalization_table(results, method_test_sets):
    """Per method, metric, ROI, model and subject: the test score at the val-selected layer, fold-averaged."""
    parts = []
    for metric in METRICS:
        selected = gen.select_fits(results, metric).sort_values('test_set')
        for method, test_sets in method_test_sets.items():
            d = selected[selected['test_set'].isin(test_sets)]
            g = (d.groupby(['ROI', 'model_name', 'subj'], sort=False)
                 .agg(score=(metric, 'mean'), layer=('layer', lambda s: '|'.join(map(str, s))),
                      n_test_sets=('test_set', 'nunique'))
                 .reset_index())
            if (g['n_test_sets'] != len(test_sets)).any():
                raise ValueError(f'{method}: not every fit has all of {test_sets}')
            parts.append(g.rename(columns={'model_name': 'model'})
                         .assign(condition=method, metric=metric).drop(columns='n_test_sets'))
    best = pd.concat(parts, ignore_index=True)
    keep = [model in ce.models_for(roi) for roi, model in zip(best['ROI'], best['model'])]
    return best[keep]


def generalization_layer_profiles(results, method_test_sets):
    """Contrastive model, every layer: test scores per method and subject, averaged over the method's test sets."""
    test = results[(results['partition'] == 'test') & (results['model_name'] == CONTRASTIVE)]
    parts = []
    for method, test_sets in method_test_sets.items():
        d = test[test['test_set'].isin(test_sets)]
        parts.append(d.groupby(['ROI', 'subj', 'layer'])[METRICS].mean().reset_index().assign(condition=method))
    return pd.concat(parts, ignore_index=True)


def reference_layer_profiles(combined, ds, condition):
    test = combined[combined['partition'] == 'test']
    parts = [ce.matched_units(test, roi, CONTRASTIVE, ds.roi_domain) for roi in ds.rois]
    d = pd.concat(parts)
    return d.groupby(['ROI', 'subj', 'layer'])[METRICS].mean().reset_index().assign(condition=condition)


def load_permutation_tests(ds, out_dir, methods):
    """08's replication tests and 09's per-method tests, with a ``condition`` column; absent files are skipped."""
    files = {'replication': ds.analysis_dir(perm.PERMUTATION_SUBDIR) / perm.RESULTS_FN}
    files.update({m: out_dir / f'permutation-tests-{m}.csv' for m in methods})
    dfs = []
    for condition, fn in files.items():
        if fn.exists():
            dfs.append(pd.read_csv(fn).assign(condition=condition))
        else:
            print(f'permutation tests of {condition} not found ({fn}); not counted')
    return pd.concat(dfs, ignore_index=True) if dfs else None


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def compare_conditions(best, conditions):
    rows = []
    for (metric, roi, model), g in best.groupby(['metric', 'ROI', 'model'], sort=False):
        scores = {c: g[g['condition'] == c].set_index('subj')['score'] for c in conditions}
        rep, orig = scores['replication'], scores['original']
        for c, s in scores.items():
            if s.empty:
                continue
            row = {'metric': metric, 'ROI': roi, 'model': ce.label(model), 'condition': c, 'n': len(s),
                   'mean': s.mean(), 'sd': s.std(ddof=1)}
            if c != 'replication' and not rep.empty:
                pair = pd.concat([s, rep], axis=1, join='inner').dropna()
                if len(pair) > 1 and c != 'original':
                    row['diff_vs_replication'] = (pair.iloc[:, 0] - pair.iloc[:, 1]).mean()
                    row['paired_p_vs_replication'] = stats.ttest_rel(pair.iloc[:, 0], pair.iloc[:, 1]).pvalue
            if c != 'original' and len(orig) > 1 and len(s) > 1:
                row['diff_vs_original'] = s.mean() - orig.mean()
                row['welch_p_vs_original'] = stats.ttest_ind(s, orig, equal_var=False, nan_policy='omit').pvalue
            rows.append(row)
    return pd.DataFrame(rows)


def contrastive_ttests(best, condition_ds):
    """Paired t-tests across subjects, contrastive vs. each other model (as 04), per condition."""
    rows = []
    for (condition, metric, roi), g in best.groupby(['condition', 'metric', 'ROI'], sort=False):
        alpha = plots.bonferroni_alpha(condition_ds[condition].rois)
        scores = {m: s.set_index('subj')['score'] for m, s in g.groupby('model', sort=False)}
        for model in ce.models_for(roi)[1:]:
            pair = pd.concat([scores[CONTRASTIVE], scores[model]], axis=1, join='inner')
            t, p = stats.ttest_rel(pair.iloc[:, 0], pair.iloc[:, 1])
            rows.append({'condition': condition, 'metric': metric, 'ROI': roi, 'model_b': model,
                         'label_b': ce.label(model), 'n_subjects': len(pair),
                         'mean_diff': (pair.iloc[:, 0] - pair.iloc[:, 1]).mean(), 't': t, 'p': p,
                         'n_tests': round(0.05 / alpha), 'significant': bool((p < alpha) and t > 0)})
    return pd.DataFrame(rows)


def permutation_counts(perm_tests):
    if perm_tests is None:
        return None
    return (perm_tests.groupby(['condition', 'metric', 'ROI', 'model_b'], sort=False)
            .agg(n_significant=('significant', 'sum'), n_subjects=('subj', 'nunique'),
                 mean_diff=('diff', 'mean'))
            .reset_index()
            .assign(label_b=lambda d: d['model_b'].map(ce.label)))


def print_summary(ttests, counts, conditions, run_names):
    print('contrastive > alternative, Bonferroni-significant group t-tests '
          '(untrained / GistPC / Gabor | face-trained); permutation: significant subject tests')
    low_level = ttests['model_b'] != 'alexnet-vggface'
    for c in conditions:
        for metric in METRICS:
            sel = (ttests['condition'] == c) & (ttests['metric'] == metric)
            low, face = ttests[sel & low_level], ttests[sel & ~low_level]
            line = (f'  {condition_label(c, run_names):35s} {metric:8s}: {low["significant"].sum():2d} of {len(low):2d}'
                    f' | {face["significant"].sum()} of {len(face)}')
            if counts is not None:
                pc = counts[(counts['condition'] == c) & (counts['metric'] == metric)]
                if len(pc):
                    line += f'   permutation: {pc["n_significant"].sum()} of {pc["n_subjects"].sum()}'
            print(line)
    print()


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def plot_best_layers(best, rois, conditions, colors, run_names, path, metric):
    """Per ROI and model, one bar per condition (mean over subjects) with subject dots."""
    rng = np.random.default_rng(0)
    best = best[best['metric'] == metric]
    width = 0.84 / len(conditions)
    offsets = (np.arange(len(conditions)) - (len(conditions) - 1) / 2) * width
    fig, axs = panel_grid(len(rois), 6, 4.2)
    lo = min(0, best['score'].min())
    for ax, roi in zip(axs, rois):
        models = ce.models_for(roi)
        for i, model in enumerate(models):
            for offset, c in zip(offsets, conditions):
                data = best[(best['ROI'] == roi) & (best['model'] == model) & (best['condition'] == c)]['score']
                if data.empty:
                    continue
                ax.bar(i + offset, np.nanmean(data), width=width * 0.9, color=colors[c], zorder=2)
                ax.scatter(i + offset + rng.uniform(-width / 5, width / 5, len(data)), data, s=5,
                           color='k', alpha=0.5, linewidths=0, zorder=3)
        ax.axhline(0, color='k', linewidth=1, zorder=1)
        ax.grid(axis='y', linewidth=0.3, zorder=0)
        ax.set_ylim(lo - 0.05, 1)
        ax.set_title(roi, fontsize=14)
        ax.set_xlim(-0.55, len(models) - 0.45)
        ax.set_xticks(range(len(models)))
        ax.set_xticklabels([plots.PAPER_MODEL_LABELS[m] for m in models], fontsize=10)
        ax.tick_params(length=0)
        despine(ax)
    for ax in axs[::N_COLS]:
        ax.set_ylabel('Model-brain correlation (r)', fontsize=11)
    handles = [plt.Rectangle((0, 0), 1, 1, color=colors[c]) for c in conditions]
    fig.legend(handles, [condition_label(c, run_names) for c in conditions], loc='upper center',
               ncol=len(conditions), frameon=False, fontsize=10, bbox_to_anchor=(0.5, 0.965))
    fig.suptitle(f'{plots.PAPER_METRIC_TITLES[metric]}: best-layer test scores per condition',
                 fontsize=16, x=0.01, ha='left')
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    save(path)


def plot_contrastive_advantage(best, ttests, rois, conditions, colors, run_names, path, metric):
    """Per ROI and alternative model: r(contrastive) - r(alternative) per condition, mean +- SEM over subjects.
    Filled markers: Bonferroni-significant paired t-test (contrastive > alternative)."""
    rng = np.random.default_rng(0)
    best = best[best['metric'] == metric]
    tt = ttests[ttests['metric'] == metric].set_index(['condition', 'ROI', 'model_b'])['significant']
    step = 0.8 / len(conditions)
    offsets = (np.arange(len(conditions)) - (len(conditions) - 1) / 2) * step
    fig, axs = panel_grid(len(rois), 5, 3.8)
    for ax, roi in zip(axs, rois):
        alternatives = ce.models_for(roi)[1:]
        for i, model in enumerate(alternatives):
            for offset, c in zip(offsets, conditions):
                d = best[(best['ROI'] == roi) & (best['condition'] == c)]
                a = d[d['model'] == CONTRASTIVE].set_index('subj')['score']
                b = d[d['model'] == model].set_index('subj')['score']
                diff = (a - b).dropna()
                if diff.empty:
                    continue
                x = i + offset
                ax.scatter(x + rng.uniform(-step / 6, step / 6, len(diff)), diff, s=5, color=colors[c],
                           alpha=0.6, linewidths=0, zorder=2)
                significant = tt.get((c, roi, model), False)
                ax.errorbar(x, diff.mean(), yerr=stats.sem(diff) if len(diff) > 1 else None, fmt='o', ms=6,
                            color=colors[c], mfc=colors[c] if significant else 'white', mec=colors[c], mew=1.5,
                            elinewidth=1.5, capsize=0, zorder=3)
            if i:
                ax.axvline(i - 0.5, color='0.85', linewidth=0.5, zorder=0)
        ax.axhline(0, color='k', linewidth=1, zorder=1)
        ax.grid(axis='y', linewidth=0.3, zorder=0)
        ax.set_title(roi, fontsize=14)
        ax.set_xlim(-0.5, len(alternatives) - 0.5)
        ax.set_xticks(range(len(alternatives)))
        ax.set_xticklabels([f'vs. {plots.PAPER_MODEL_LABELS[m]}' for m in alternatives], fontsize=10)
        ax.tick_params(length=0)
        despine(ax)
    for ax in axs[::N_COLS]:
        ax.set_ylabel('r(contrastive) - r(alternative)', fontsize=11)
    handles = [Line2D([], [], marker='o', linestyle='', color=colors[c], ms=7) for c in conditions]
    labels = [condition_label(c, run_names) for c in conditions]
    handles += [Line2D([], [], marker='o', linestyle='', color='gray', ms=7),
                Line2D([], [], marker='o', linestyle='', color='gray', mfc='white', mew=1.5, ms=7)]
    labels += ['group t-test significant', 'not significant']
    fig.legend(handles, labels, loc='upper center', ncol=len(labels), frameon=False, fontsize=10,
               bbox_to_anchor=(0.5, 0.965))
    fig.suptitle(f'{plots.PAPER_METRIC_TITLES[metric]}: contrastive advantage per condition '
                 '(mean +- SEM across subjects; Bonferroni-corrected paired t-tests)',
                 fontsize=15, x=0.01, ha='left')
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    save(path)


def plot_layer_profiles(profiles, rois, conditions, colors, run_names, path, metric):
    """Contrastive model, matched-domain units: test score per layer, mean +- SEM over subjects."""
    layers = plots.LAYERS
    x = np.arange(len(layers))
    fig, axs = panel_grid(len(rois), 5, 3.8)
    for ax, roi in zip(axs, rois):
        for c in conditions:
            d = profiles[(profiles['ROI'] == roi) & (profiles['condition'] == c)]
            if d.empty:
                continue
            g = d.groupby('layer')[metric].agg(['mean', 'sem']).reindex(layers)
            ax.plot(x, g['mean'], color=colors[c], linewidth=2, linestyle='--' if c == 'original' else '-',
                    label=condition_label(c, run_names))
            ax.fill_between(x, g['mean'] - g['sem'], g['mean'] + g['sem'], color=colors[c], alpha=0.15,
                            linewidth=0)
        ax.axhline(0, color='k', linewidth=1)
        ax.grid(linewidth=0.3)
        ax.set_title(roi, fontsize=14)
        ax.set_xticks(x)
        ax.set_xticklabels(layers, rotation=90, fontsize=7)
        despine(ax)
    for ax in axs[::N_COLS]:
        ax.set_ylabel(f'{metric} (test)', fontsize=11)
    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=len(labels), frameon=False, fontsize=10,
               bbox_to_anchor=(0.5, 0.965))
    fig.suptitle(f'Contrastive model, matched-domain units: {plots.PAPER_METRIC_TITLES[metric]} per layer',
                 fontsize=15, x=0.01, ha='left')
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    save(path)


def plot_significance_overview(ttests, counts, rois, conditions, run_names, path):
    """Rows: ROI x alternative model; columns: conditions. Cells: fraction of subjects with a significant
    permutation test (k/n); '*': significant group t-test. The original has no permutation tests."""
    rows = [(roi, m) for roi in rois for m in ce.models_for(roi)[1:]]
    fig, axs = plt.subplots(1, len(METRICS), figsize=(1.1 * len(conditions) * len(METRICS) + 4, 0.28 * len(rows) + 2.2),
                            sharey=True, gridspec_kw={'wspace': 0.05})
    cmap = plt.get_cmap('Blues').copy()
    cmap.set_bad('0.93')
    for ax, metric in zip(np.atleast_1d(axs), METRICS):
        tt = ttests[ttests['metric'] == metric].set_index(['condition', 'ROI', 'model_b'])['significant']
        pc = None if counts is None else \
            counts[counts['metric'] == metric].set_index(['condition', 'ROI', 'model_b'])
        frac = np.full((len(rows), len(conditions)), np.nan)
        for i, (roi, model) in enumerate(rows):
            for j, c in enumerate(conditions):
                text = ''
                if pc is not None and (c, roi, model) in pc.index:
                    k, n = pc.loc[(c, roi, model), ['n_significant', 'n_subjects']]
                    frac[i, j] = k / n
                    text = f'{int(k)}/{int(n)}'
                if tt.get((c, roi, model), False):
                    text += ' *'
                if text:
                    ax.text(j, i, text.strip(), ha='center', va='center', fontsize=8,
                            color='white' if frac[i, j] > 0.6 else 'k')
        im = ax.imshow(np.ma.masked_invalid(frac), cmap=cmap, vmin=0, vmax=1, aspect='auto')
        for i in range(1, len(rows)):
            if rows[i][0] != rows[i - 1][0]:
                ax.axhline(i - 0.5, color='white', linewidth=3)
        ax.set_xticks(range(len(conditions)))
        ax.set_xticklabels([condition_label(c, run_names) for c in conditions], rotation=40, ha='right', fontsize=9)
        ax.tick_params(length=0)
        ax.set_title(plots.PAPER_METRIC_TITLES[metric], fontsize=12)
        for spine in ax.spines.values():
            spine.set_visible(False)
    first = np.atleast_1d(axs)[0]
    first.set_yticks(range(len(rows)))
    first.set_yticklabels([f'{roi}  vs. {ce.label(m)}' for roi, m in rows], fontsize=8)
    cbar = fig.colorbar(im, ax=axs, fraction=0.03, pad=0.02)
    cbar.set_label('fraction of subjects: permutation test significant', fontsize=9)
    fig.suptitle('Contrastive > alternative. Cells: subjects with a significant permutation test '
                 '(gray: none run); *: significant group t-test (Bonferroni)', fontsize=11, x=0.01, y=0.98, ha='left')
    save(path)


# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--original', type=Path, default=config.ANALYSIS_DIR / 'original_encoding',
                        help='unzipped 3-Encoding folder from the Dataverse')
    parser.add_argument('--ood-types', nargs='+', default=gen.OOD_TYPES,
                        help="OOD test sets 09 was run with (default: unusual)")
    args = parser.parse_args()

    ds, nsd_ds = datasets.get('laion'), datasets.get('nsd')
    condition_ds = {'original': nsd_ds, 'replication': ds}
    run_names = {'original': 'NSD, paper', 'replication': 'LAION, ours'}
    out_dir = ds.analysis_dir(gen.GENERALIZATION_SUBDIR)
    loaddirs = {'original': args.original, 'replication': ds.analysis_dir(config.ENCODING_SUBDIR)}
    for run, loaddir in loaddirs.items():
        if not loaddir.is_dir():
            raise SystemExit(f'{run}: {loaddir} does not exist')

    # original and replication, as compare_encoding.py
    combined, best, profiles = {}, [], []
    for run in REFERENCES:
        rds = condition_ds[run]
        combined[run] = plots.load_encoding_results([loaddirs[run]], plots.MODEL_NAMES, rds.rois, rds.subjects)
        best.append(ce.best_layer_table(combined[run], rds, run).rename(columns={'run': 'condition'}))
        profiles.append(reference_layer_profiles(combined[run], rds, run))

    # generalization methods, as 09 test
    splits = complete_splits(out_dir / 'results', ds.subjects, ds.rois)
    method_test_sets = gen.methods(splits, args.ood_types)
    if not method_test_sets:
        raise SystemExit(f'no complete generalization splits in {out_dir / "results"}; run 09 fit')
    results = gen.load_results(out_dir / 'results', ds.subjects, ds.rois, splits, gen.MODEL_NAMES)
    best.append(generalization_table(results, method_test_sets))
    profiles.append(generalization_layer_profiles(results, method_test_sets))
    condition_ds.update({m: ds for m in method_test_sets})

    conditions = REFERENCES + list(method_test_sets)
    colors = condition_colors(conditions)
    columns = ['condition', 'metric', 'ROI', 'model', 'subj', 'layer', 'score']
    best = pd.concat(best, ignore_index=True)[columns]
    profiles = pd.concat(profiles, ignore_index=True)

    comparison = compare_conditions(best, conditions)
    ttests = contrastive_ttests(best, condition_ds)
    counts = permutation_counts(load_permutation_tests(ds, out_dir, list(method_test_sets)))
    print_summary(ttests, counts, conditions, run_names)

    table_dir = ds.analysis_dir('generalization_comparison')
    fig_dir = ds.figure_dir('Generalization-Comparison')
    written = []
    tables = [('best-layer-scores', best), ('condition-comparison', comparison), ('contrastive-ttests', ttests),
              ('permutation-counts', counts)]
    for name, df in tables:
        if df is not None:
            written.append(table_dir / f'{name}.csv')
            df.to_csv(written[-1], index=False)

    rois = list(ds.rois)  # LAION's ROIs; the original has no bars where it lacks an ROI
    for metric in METRICS:
        written.append(fig_dir / f'best-layers-{metric}.png')
        plot_best_layers(best, rois, conditions, colors, run_names, written[-1], metric)
        written.append(fig_dir / f'contrastive-advantage-{metric}.png')
        plot_contrastive_advantage(best, ttests, rois, conditions, colors, run_names, written[-1], metric)
        written.append(fig_dir / f'layer-profiles-{metric}.png')
        plot_layer_profiles(profiles, rois, conditions, colors, run_names, written[-1], metric)
    written.append(fig_dir / 'significance-overview.png')
    plot_significance_overview(ttests, counts, rois, conditions, run_names, written[-1])
    print('\n'.join(f'wrote {path}' for path in written))


if __name__ == '__main__':
    main()
