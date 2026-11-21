"""Independent exploratory TP/FP elongation comparison; original files stay unchanged."""
from pathlib import Path
import argparse
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pipeline as P

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', required=True, help='Folder containing original ShipsNet PNG files')
    parser.add_argument('--out', default=str(ROOT / 'results' / 'tp_fp_analysis'))
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()

    output = Path(args.out)
    output.mkdir(parents=True, exist_ok=True)
    print('Loading original dataset...', flush=True)
    images, labels, names = P.load_dataset(args.data)
    train, val, test = P.stratified_split(labels, args.seed)
    print('Train:', len(train), 'Validation:', len(val), 'Test:', len(test), flush=True)

    # These are DEFAULT settings, NOT the validation-tuned milestone settings.
    params = P.DEFAULT_PARAMS.copy()
    rule = P.DEFAULT_RULE.copy()
    print('Extracting test features using DEFAULT_PARAMS...', flush=True)
    features = P.extract_all(images[test], params)
    predictions, reasons = P.decide(features, rule)
    truth = labels[test]
    tp = (truth == 1) & (predictions == 1)
    fp = (truth == 0) & (predictions == 1)
    fn = (truth == 1) & (predictions == 0)
    print('Default-rule TP:', int(tp.sum()), 'FP:', int(fp.sum()), 'FN:', int(fn.sum()))
    print('These numbers may differ from the milestone (which tuned parameters on validation).')

    fields = ['file', 'true', 'pred', 'group'] + list(P.FEATURE_NAMES)
    with (output / 'test_features.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for i, idx in enumerate(test):
            group = 'TP' if tp[i] else 'FP' if fp[i] else 'FN' if fn[i] else 'other'
            row = {'file': names[idx], 'true': int(truth[i]), 'pred': int(predictions[i]), 'group': group}
            for key in P.FEATURE_NAMES:
                row[key] = round(float(features[key][i]), 4)
            writer.writerow(row)

    tp_values = features['elongation'][tp]
    fp_values = features['elongation'][fp]
    plt.figure(figsize=(9, 5))
    if len(tp_values):
        plt.hist(tp_values, bins=25, alpha=0.6, label=f'TP ({len(tp_values)})')
    if len(fp_values):
        plt.hist(fp_values, bins=25, alpha=0.6, label=f'FP ({len(fp_values)})')
    plt.xlabel('Elongation')
    plt.ylabel('Number of images')
    plt.title('Test set: TP vs FP (default pipeline, exploratory)')
    plt.legend()
    plt.tight_layout()
    plt.savefig(output / 'elongation_comparison.png', dpi=150)
    plt.close()

    print('\nThreshold | FP removed | TP lost | TP retained')
    with (output / 'threshold_comparison.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['max_elongation', 'fp_removed', 'tp_lost', 'tp_retained'])
        for limit in [4, 5, 6, 8, 10, 12, 15, 20]:
            removed = int((fp_values > limit).sum())
            lost = int((tp_values > limit).sum())
            kept = int((tp_values <= limit).sum())
            writer.writerow([limit, removed, lost, kept])
            print(f'{limit:9} | {removed:10} | {lost:7} | {kept:11}')

    print('\nSaved to:', output)
    print('CAUTION: This is a diagnostic on the existing test split, not validation tuning.')
    print('Do not choose a final threshold based on this test-set table.')


if __name__ == '__main__':
    main()