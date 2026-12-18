"""All analysis utilities for npmisr-baseline1029.

This file is intentionally self-contained. Training imports only
write_visualization_manifest, write_epoch_popularity, and
save_embedding_snapshot. The other functions are available through the CLI.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import pickle
from collections import Counter
from pathlib import Path

import numpy as np


def raw_sessions(obj):
    if isinstance(obj, tuple) and len(obj) >= 1:
        return obj[0]
    if isinstance(obj, dict):
        for key in ('sessions', 'inputs', 'train', 'data'):
            if key in obj:
                return obj[key]
    return obj


def make_bins(train_data, n=5):
    freq = Counter(int(x) for s in raw_sessions(train_data) for x in s if int(x) != 0)
    ordered = sorted(((count, item) for item, count in freq.items() if count > 0), key=lambda x: (x[0], x[1]))
    if not ordered:
        raise ValueError('No non-padding training items found')
    bins = []
    for index in range(n):
        lo = (len(ordered) * index) // n
        hi = max(lo + 1, (len(ordered) * (index + 1)) // n)
        part = ordered[lo:min(hi, len(ordered))]
        bins.append((f'B{index + 1}', part[0][0], part[-1][0], {item for _, item in part}))
    return freq, bins

def render_embedding_snapshot(snapshot_path, out_dir=None, seed=2020):
    """Render one saved high-dimensional snapshot to PNG and PDF."""
    snapshot_path = Path(snapshot_path)
    output = Path(out_dir) if out_dir is not None else snapshot_path.with_suffix('')
    plot_embeddings(snapshot_path, output, seed=seed)
    return output.with_suffix('.png'), output.with_suffix('.pdf')

def write_visualization_manifest(out_dir, dataset, model):
    out = Path(out_dir) / dataset / model
    out.mkdir(parents=True, exist_ok=True)
    (out / 'visualize_embeddings_command.txt').write_text(
        'python analysis/analysis.py plot-embeddings '
        '--input embeddings_epoch_000.npz --out embeddings_epoch_000\n',
        encoding='utf-8')


def write_epoch_popularity(train_data, predictions, out_dir, dataset, model, epoch):
    freq, bins = make_bins(train_data)
    item_bin = {item: (name, lo, hi) for name, lo, hi, ids in bins for item in ids}
    total_positions = max(1, sum(len(recs) for _, recs in predictions))
    total_interactions = max(1, sum(freq.values()))
    stats = {name: {'target': 0, 'hit': 0, 'exposure': 0} for name, *_ in bins}
    unseen = 0
    for target, recs in predictions:
        info = item_bin.get(int(target))
        if info is None:
            unseen += 1
            continue
        name = info[0]
        stats[name]['target'] += 1
        stats[name]['hit'] += int(int(target) in recs)
        stats[name]['exposure'] += sum(item_bin.get(int(item), ('', 0, 0))[0] == name for item in recs)

    out = Path(out_dir) / dataset / model / f'epoch_{int(epoch):03d}'
    out.mkdir(parents=True, exist_ok=True)
    path = out / 'popularity_metrics.csv'
    fields = ['dataset', 'model', 'epoch', 'bin', 'frequency_min', 'frequency_max', 'item_count', 'target_session_count', 'hit_count', 'HR@20', 'exposure_count', 'exposure_share', 'interaction_count', 'interaction_share', 'exposure_ratio', 'unseen_target_sessions']
    with path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for name, lo, hi, ids in bins:
            state = stats[name]
            interactions = sum(freq[item] for item in ids)
            exposure_share = state['exposure'] / total_positions
            interaction_share = interactions / total_interactions
            writer.writerow({
                'dataset': dataset, 'model': model, 'epoch': epoch, 'bin': name,
                'frequency_min': lo, 'frequency_max': hi, 'item_count': len(ids),
                'target_session_count': state['target'], 'hit_count': state['hit'],
                'HR@20': state['hit'] / state['target'] if state['target'] else '',
                'exposure_count': state['exposure'], 'exposure_share': exposure_share,
                'interaction_count': interactions, 'interaction_share': interaction_share,
                'exposure_ratio': exposure_share / interaction_share if interaction_share else '',
                'unseen_target_sessions': unseen,
            })
    (out / 'bin_definition.json').write_text(json.dumps({
        'tie_break': '(frequency ascending, item id ascending)',
        'bins': [{'bin': name, 'frequency_min': lo, 'frequency_max': hi, 'item_count': len(ids)} for name, lo, hi, ids in bins],
        'unseen_target_sessions': unseen,
    }, indent=2), encoding='utf-8')

    print(f'[Analysis][Epoch {epoch}][{model}][{dataset}] B1-B5 popularity summary')
    print('  bin | HR@20 | exposure | interaction | ER')
    for name, _, _, ids in bins:
        state = stats[name]
        interactions = sum(freq[item] for item in ids)
        exposure_share = state['exposure'] / total_positions
        interaction_share = interactions / total_interactions
        hr = state['hit'] / state['target'] if state['target'] else float('nan')
        er = exposure_share / interaction_share if interaction_share else float('nan')
        print(f'  {name:>2}  | {hr:6.4f} | {exposure_share:8.4f} | {interaction_share:11.4f} | {er:6.3f}')
    print(f'  target-unseen-in-training: {unseen}; csv: {path}')
    return path


def save_embedding_snapshot(embedding, train_data, out_dir, dataset, model, epoch):
    freq, _ = make_bins(train_data)
    ordered = sorted(freq.items(), key=lambda pair: (-pair[1], pair[0]))
    head_items = set()
    cumulative = 0
    total = max(1, sum(freq.values()))
    for item, count in ordered:
        cumulative += count
        if cumulative / total <= 0.80:
            head_items.add(item)
    matrix = embedding.detach().cpu().numpy().astype(np.float32)
    # Only visualize items observed in the raw training sessions. Padding and
    # zero-frequency vocabulary rows are excluded instead of being mislabeled
    # as tail items.
    ids = np.asarray(sorted(item for item in freq if 0 < int(item) < matrix.shape[0]), dtype=np.int64)
    matrix = matrix[ids]
    head_mask = np.asarray([int(item) in head_items for item in ids], dtype=bool)
    out = Path(out_dir) / dataset / model
    out.mkdir(parents=True, exist_ok=True)
    path = out / f'embeddings_epoch_{int(epoch):03d}.npz'
    np.savez_compressed(path, embeddings=matrix, item_ids=ids, head_mask=head_mask, frequency=np.asarray([freq[int(item)] for item in ids], dtype=np.int64))
    print(f'[Analysis][Embedding] model={model} epoch={epoch} valid_items={len(ids)} head_items={int(head_mask.sum())} tail_items={int((~head_mask).sum())} zero_frequency_rows_excluded={embedding.size(0) - 1 - len(ids)}')
    return path


def normalize_embeddings(matrix):
    matrix = np.asarray(matrix, dtype=np.float32)
    return matrix / np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-12)


def reduce_embeddings(matrix, seed=2020):
    try:
        import umap
        return umap.UMAP(n_components=2, random_state=seed, n_neighbors=15, metric='cosine').fit_transform(matrix), 'umap'
    except ImportError:
        from sklearn.manifold import TSNE
        perplexity = min(30.0, max(5.0, (len(matrix) - 1) / 3.0))
        return TSNE(n_components=2, random_state=seed, perplexity=perplexity, metric='cosine', init='random').fit_transform(matrix), 'tsne'


def plot_embeddings(input_path, out_path, seed=2020):
    import matplotlib.pyplot as plt
    data = np.load(input_path)
    matrix = normalize_embeddings(data['embeddings'])
    head = data['head_mask'].astype(bool)
    coords, method = reduce_embeddings(matrix, seed)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 7), dpi=180)
    ax.scatter(coords[head, 0], coords[head, 1], s=5, alpha=.45, c='#d95f02', label='head')
    ax.scatter(coords[~head, 0], coords[~head, 1], s=5, alpha=.45, c='#1b9e77', label='tail')
    ax.set_title(f'RetailRocket item embeddings ({method}; normalized high-D vectors)')
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_path.with_suffix('.png'), dpi=300)
    fig.savefig(out_path.with_suffix('.pdf'))


def tnhr20(matrix, head_mask):
    tail = ~head_mask
    if not tail.any() or len(matrix) < 2:
        return float('nan')
    similarity = matrix @ matrix.T
    np.fill_diagonal(similarity, -np.inf)
    k = min(20, len(matrix) - 1)
    values = []
    for item in np.flatnonzero(tail):
        neighbors = np.argpartition(-similarity[item], k - 1)[:k]
        values.append(float(head_mask[neighbors].mean()))
    return float(np.mean(values))


def plot_embedding_panels(specs, out_path, seed=2020):
    import matplotlib.pyplot as plt
    loaded = []
    for name, path in specs:
        data = np.load(path)
        ids = data['item_ids']
        if loaded and not np.array_equal(ids, loaded[0][1]):
            raise ValueError('item_ids differ across embedding panels')
        loaded.append((name, ids, normalize_embeddings(data['embeddings']), data['head_mask'].astype(bool)))
    fig, axes = plt.subplots(1, len(loaded), figsize=(7 * len(loaded), 6), squeeze=False)
    rows = []
    method = None
    for index, (name, ids, matrix, head) in enumerate(loaded):
        coords, method = reduce_embeddings(matrix, seed)
        ax = axes[0, index]
        ax.scatter(coords[head, 0], coords[head, 1], s=5, alpha=.45, c='#d95f02', label='head')
        ax.scatter(coords[~head, 0], coords[~head, 1], s=5, alpha=.45, c='#1b9e77', label='tail')
        ax.set_title(name)
        ax.legend(frameon=False)
        rows.append({'model': name, 'item_count': len(ids), 'dimension': matrix.shape[1], 'TNHR@20': tnhr20(matrix, head), 'reduction': method})
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.suptitle(f'RetailRocket item embeddings ({method}; normalized high-D vectors)')
    fig.tight_layout()
    fig.savefig(out_path.with_suffix('.png'), dpi=300)
    fig.savefig(out_path.with_suffix('.pdf'))
    with out_path.with_name(out_path.stem + '_tnhr.csv').open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def plot_popularity(csv_path, out_path):
    import matplotlib.pyplot as plt
    import pandas as pd
    data = pd.read_csv(csv_path)
    datasets = list(data['dataset'].drop_duplicates())
    if len(datasets) != 3:
        raise ValueError(f'expected exactly 3 datasets, found {datasets}')
    fig, axes = plt.subplots(3, 2, figsize=(12, 12), squeeze=False)
    for row, dataset in enumerate(datasets):
        subset = data[data.dataset == dataset]
        for model, group in subset.groupby('model'):
            group = group.sort_values('bin')
            axes[row, 0].plot(group['bin'], group['HR@20'], marker='o', label=model)
            axes[row, 1].plot(group['bin'], group['exposure_ratio'], marker='o', label=model)
        axes[row, 0].set_title(f'{dataset} — HR@20')
        axes[row, 1].set_title(f'{dataset} — exposure ratio')
        axes[row, 1].axhline(1.0, color='black', ls='--', lw=1)
        axes[row, 0].grid(alpha=.25)
        axes[row, 1].grid(alpha=.25)
    axes[0, 0].legend(frameon=False)
    axes[0, 1].legend(frameon=False)
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path.with_suffix('.png'), dpi=300)
    fig.savefig(out_path.with_suffix('.pdf'))


def audit(project):
    project = Path(project)
    expected = ['pretrain/datasets/retailrocket/train.txt', 'pretrain/datasets/retailrocket/test.txt', 'pretrain/datasets/retailrocket/all_train_seq.txt', 'basic/model.py', 'basic/main.py', 'pretrain/model.py', 'pretrain/main.py']
    files = {item: (project / item).exists() for item in expected}
    checkpoints = [str(path.relative_to(project)) for pattern in ('**/*.pth', '**/*.pt', '**/*.ckpt') for path in project.glob(pattern) if 'analysis' not in path.parts]
    return {'project': project.name, 'project_root': str(project.resolve()), 'expected_files': files, 'all_expected_files_present': all(files.values()), 'checkpoints_found': sorted(checkpoints), 'status': 'ready' if all(files.values()) else 'runtime_assets_required'}


def main():
    parser = argparse.ArgumentParser(description='All NP-MiSR analysis utilities')
    sub = parser.add_subparsers(dest='command', required=True)
    audit_parser = sub.add_parser('audit'); audit_parser.add_argument('--project', type=Path, default=Path(__file__).resolve().parents[1]); audit_parser.add_argument('--out', type=Path)
    single_parser = sub.add_parser('plot-embeddings'); single_parser.add_argument('--input', type=Path, required=True); single_parser.add_argument('--out', type=Path, required=True); single_parser.add_argument('--seed', type=int, default=2020)
    panel_parser = sub.add_parser('plot-panel'); panel_parser.add_argument('--input', action='append', required=True, help='Model=embedding.npz'); panel_parser.add_argument('--out', type=Path, required=True); panel_parser.add_argument('--seed', type=int, default=2020)
    pop_parser = sub.add_parser('plot-popularity'); pop_parser.add_argument('--csv', type=Path, required=True); pop_parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'audit':
        result = audit(args.project); text = json.dumps(result, ensure_ascii=False, indent=2); print(text)
        if args.out: args.out.write_text(text + '\n', encoding='utf-8')
    elif args.command == 'plot-embeddings': plot_embeddings(args.input, args.out, args.seed)
    elif args.command == 'plot-panel': plot_embedding_panels([spec.split('=', 1) for spec in args.input], args.out, args.seed)
    elif args.command == 'plot-popularity': plot_popularity(args.csv, args.out)


if __name__ == '__main__':
    main()
