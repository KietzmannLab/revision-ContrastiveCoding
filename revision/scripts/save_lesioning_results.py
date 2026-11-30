"""Save the selective-lesion results and activation/cost correlations of ``02_lesioning.py``.

``02_lesioning.py`` caches only the randomized control; the lesions of the selective units
and the act/cost r of the Fig. 2 scatters are only printed. This script reruns the same
steps (readout model, unlesioned accuracies, selective-unit activations, lesion sweep)
and saves them to ``analysis_outputs/2-Lesioning``:

- ``selective_lesion_results.npy``: ``acc`` (unlesioned per-category top-5 accuracy), per
  lesion domain ``lsn_acc``, and ``selective_unit_acts`` (domain -> layer -> per-category
  mean activation of the selective units). Reused on later runs unless --overwrite, so the
  correlations can be recomputed without a GPU.
- ``selective_act_cost_r.csv``: Pearson r between the selective units' activation and the
  accuracy change after lesioning them (-100 * cost, as in the scatters), per domain x layer.

The relu6 values (the Fig. 2 scatters) are printed next to the values in the paper.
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

from dnffa import config  # noqa: E402
from dnffa.stats import finite_mask  # noqa: E402

lesioning = importlib.import_module('02_lesioning')

SCATTER_LAYER = 'relu6'
MIN_VALID = 750  # as in valid_pearsonr and plot_act_cost_scatters
PAPER_R = {'faces': -0.61, 'bodies': -0.46, 'scenes': -0.67, 'characters': -0.55}


def compute_results(model_name, device):
    lesioning.free_gpu()
    DNN, LSN, _ = lesioning.build_lesion_model(model_name, device)
    analysis_layers = DNN.layer_names_fmt[:-1]

    prelesion_accs = lesioning.unlesioned_accs(LSN)
    print('pre-lesion top-5 acc:', np.mean(prelesion_accs), np.std(prelesion_accs))

    LSN.get_selective_unit_acts(layers=analysis_layers)
    lesioning.free_gpu()

    results = lesioning.run_lesion_sweep(LSN, prelesion_accs)
    results['selective_unit_acts'] = {
        domain: {layer: np.asarray(acts, dtype=np.float64) for layer, acts in layer_acts.items()}
        for domain, layer_acts in LSN.selective_unit_acts.items()
    }
    results['layers'] = [l for l in analysis_layers if 'flatten' not in l]
    return results


def act_cost_correlations(results):
    rows = []
    for domain in lesioning.LESION_DOMAINS:
        if domain not in results['selective_unit_acts']:
            continue
        y = -100 * (results['acc'] - results[domain]['lsn_acc'])
        for layer in results['layers']:
            x = results['selective_unit_acts'][domain][layer]
            valid = finite_mask(x, y)
            n_valid = int(np.sum(valid))
            r, p = stats.pearsonr(x[valid], y[valid]) if n_valid > MIN_VALID else (np.nan, np.nan)
            rows.append({'domain': domain, 'layer': layer, 'r': r, 'p': p, 'n_valid_categories': n_valid})
    return pd.DataFrame(rows)


def print_scatter_summary(df):
    scatter = df[(df['layer'] == SCATTER_LAYER) & df['domain'].isin(lesioning.CORE_DOMAINS)].set_index('domain')
    scatter = scatter.loc[[d for d in lesioning.CORE_DOMAINS if d in scatter.index]]
    scatter['r_paper'] = pd.Series(PAPER_R)
    print(f'activation/cost r at {SCATTER_LAYER} (Fig. 2 scatters):')
    with pd.option_context('display.width', 200, 'display.float_format', '{:.4g}'.format):
        print(scatter[['r', 'r_paper', 'p', 'n_valid_categories']].to_string())
    print('mean +- sd over domains:', scatter['r'].mean(), scatter['r'].std(ddof=0))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--model', default=config.MODEL_NAME)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--overwrite', action='store_true', help='recompute the cached selective-lesion results')
    args = parser.parse_args()

    outdir = config.analysis_dir(config.LESIONING_SUBDIR)
    results = lesioning.cached(outdir / 'selective_lesion_results.npy',
                               lambda: compute_results(args.model, args.device), args.overwrite)

    df = act_cost_correlations(results)
    csv_path = outdir / 'selective_act_cost_r.csv'
    df.to_csv(csv_path, index=False)
    print_scatter_summary(df)
    print(f'\nwrote {csv_path}')


if __name__ == '__main__':
    main()
