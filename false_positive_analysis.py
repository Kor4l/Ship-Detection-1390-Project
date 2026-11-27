"""Analyze saved false positives without changing the original ship detector."""
from pathlib import Path
import csv
import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import json
from pipeline import DEFAULT_PARAMS, response_image, binary_mask, extract_features

ROOT = Path(__file__).resolve().parent
ERRORS = ROOT / 'results' / 'errors'
CSV_FILE = ROOT / 'results' / 'errors.csv'
OUTPUT = ROOT / 'results' / 'fp_analysis'
CATEGORIES = ['FP_partial_ship_or_edge_object', 'FP_bright_object_on_water']

def load_params():
    settings=ROOT/'results'/'tuned_settings.json'
    if settings.exists():return json.loads(settings.read_text())['params']
    return DEFAULT_PARAMS

def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    params=load_params()
    saved = {}
    if CSV_FILE.exists():
        with CSV_FILE.open('r', newline='', encoding='utf-8-sig') as f:
            for row in csv.DictReader(f):
                saved[row['file']] = row

    rows = []
    for category in CATEGORIES:
        folder = ERRORS / category
        if not folder.exists():
            print('Folder not found:', folder)
            continue
        images = sorted(folder.glob('*.png'))
        print(category, ':', len(images), 'images')
        target = OUTPUT / category
        target.mkdir(exist_ok=True)

        for path in images:
            img = cv2.imread(str(path))
            if img is None:
                print('Could not read:', path.name)
                continue
            img=cv2.resize(img,(80,80),interpolation=cv2.INTER_NEAREST)
            resp=response_image(img,params)
            mask=binary_mask(resp,params)
            features=extract_features(img,params)

            # Show exactly the largest connected component selected by pipeline.py
            count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
            selected = np.zeros_like(mask)
            overlay = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).copy()
            if count > 1:
                index = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
                selected[labels == index] = 255
                overlay[selected > 0] = (0.6 * overlay[selected > 0] +
                                         0.4 * np.array([255, 40, 40])).astype(np.uint8)
                contours, _ = cv2.findContours(selected, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(overlay, contours, -1, (255, 0, 0), 2)

            original = saved.get(path.name, {})
            fig, axes = plt.subplots(1, 3, figsize=(12, 4))
            axes[0].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            axes[0].set_title('Original image')
            axes[1].imshow(mask, cmap='gray', vmin=0, vmax=255)
            axes[1].set_title('Binary mask')
            axes[2].imshow(overlay)
            axes[2].set_title('Largest component (red)')
            for ax in axes:
                ax.axis('off')
            fig.suptitle(f'{category}\nArea={features["area"]}  Elongation={features["elongation"]:.2f}  '
                         f'Sides={features["sides"]}  Water={features["water_frac"]:.2f}', fontsize=10)
            fig.tight_layout()
            fig.savefig(target / path.name, dpi=120)
            plt.close(fig)

            row = {'file': path.name, 'category': category}
            for key in ['response', 'area', 'elongation', 'sides', 'centroid_dist', 'water_frac']:
                row['recomputed_' + key] = round(float(features[key]), 4)
                row['saved_' + key] = original.get(key, '')
            rows.append(row)

    if rows:
        with (OUTPUT / 'fp_features_comparison.csv').open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
    print('\nTotal images analyzed:', len(rows))
    print('Saved analysis to:', OUTPUT)
    print('Note: recomputed features use DEFAULT_PARAMS; saved features come from errors.csv.')


if __name__ == '__main__':
    main()