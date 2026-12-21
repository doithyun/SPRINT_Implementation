"""Compare completed paired seeds against paper v3 Table 2 (Beauty)."""
import argparse
import json
from pathlib import Path

PAPER = {
    'SASRec': {'backbone': [0.0198, 0.0297, 0.0456, 0.0132, 0.0164, 0.0203],
               'SPRINT': [0.0331, 0.0503, 0.0740, 0.0201, 0.0256, 0.0316]},
    'BERT4Rec': {'backbone': [0.0194, 0.0310, 0.0538, 0.0127, 0.0165, 0.0221],
                 'SPRINT': [0.0297, 0.0435, 0.0680, 0.0211, 0.0255, 0.0316]},
}
METRICS = ['H@5', 'H@10', 'H@20', 'N@5', 'N@10', 'N@20']


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-root', required=True)
    parser.add_argument('--backbone', choices=list(PAPER), default='SASRec')
    args = parser.parse_args()
    import pandas as pd
    root = Path(args.run_root) / args.backbone
    rows = []
    paired = []
    for seed in range(5):
        pair = []
        for method in ['backbone', 'SPRINT']:
            stage = root / f'seed_{seed}' / method
            if not (stage / 'status.json').exists():
                break
            status = json.loads((stage / 'status.json').read_text())
            if status['status'] != 'complete':
                break
            metrics = pd.read_csv(stage / f'results/rs_{seed}.csv', index_col=0).iloc[:, 0]
            pair.append({'seed': seed, 'method': method, **{k: float(metrics[k]) for k in METRICS}})
        if len(pair) == 2:
            paired.append(seed)
            rows.extend(pair)
    assert rows, 'No completed paired seeds. Run backbone and SPRINT first.'
    values = pd.DataFrame(rows)
    values.to_csv(root / 'per_seed.csv', index=False)
    comparison = []
    for metric_index, metric in enumerate(METRICS):
        base = values.loc[values.method == 'backbone', metric]
        sprint = values.loc[values.method == 'SPRINT', metric]
        b, s = base.mean(), sprint.mean()
        comparison.append({'metric': metric, 'paired_seeds': str(paired), 'n': len(paired),
            'baseline_mean': b, 'baseline_std_ddof1': base.std(ddof=1),
            'SPRINT_mean': s, 'SPRINT_std_ddof1': sprint.std(ddof=1),
            'relative_gain_percent': (s / b - 1) * 100 if b else float('nan'),
            'paper_baseline_5seed_mean': PAPER[args.backbone]['backbone'][metric_index],
            'paper_SPRINT_5seed_mean': PAPER[args.backbone]['SPRINT'][metric_index],
            'SPRINT_minus_paper': s - PAPER[args.backbone]['SPRINT'][metric_index]})
    df = pd.DataFrame(comparison)
    df.to_csv(root / 'comparison.csv', index=False)
    print(df.to_string(index=False))
    if len(paired) < 5:
        print('Preliminary: fewer than five paired seeds. Single-seed sample standard deviation is undefined.')


if __name__ == '__main__':
    main()
