# Ship Detection in Satellite Chips (ECE 1390)

Andrew White and Zidong Pu

A classical image processing pipeline that labels each 80×80 ShipsNet chip as **ship** or **no ship**. It uses a white top-hat transform, Otsu thresholding, morphological closing, connected component analysis, an HSV water mask, seven blob features, and a shallow decision tree. Main result: test ship-class F1 = 0.915 (precision 0.866, recall 0.970).

## 1. Setup
Tested with Python 3.11.

```
pip install -r requirements.txt
```

## 2. Data

Download "Ships in Satellite Imagery" from Kaggle: https://www.kaggle.com/datasets/rhammell/ships-in-satellite-imagery. Unzip it and find the folder that holds the 4000 PNG files (inside the download it is `shipsnet/shipsnet/`). Put that folder at `data/shipsnet/` in this repo. The label is read from the first character of each file name (1 = ship, 0 = no ship). The `shipsnet.json` file is not used.

## 3. Reproduce the main result
```
python run.py --data data/shipsnet --force-tree --seed 0
```

`--force-tree` is needed. Without it the script only fits the decision tree when the rule fails to beat the brightness baseline, so the final method (top-hat + tree) wouldn't run. The seed fixes both the 60/20/20 stratified split and the decision tree, so the numbers below should match exactly.

The grid search takes a while and expect an output like this:
|Method|Ship F1|Precision|Recall|
|-|-|-|-|
|Majority class| 0.000| 0.000|0.000|
|Global threshold|0.444|0.299|0.865|
|No top-hat + rule|0.904|0.918|0.890|
|Top-hat + rule|0.891|0.831|0.960|
|Top-hat + tree|0.915|0.866|0.970|

Confusion matrix for top-hat + tree is `[[570, 30], [6, 194]]`

Everything is written to `results/`:
- `tuned_settings.json`: the parameters chosen on validation
- `test_results.csv`: the table above
- `errors.csv`: every test error with its features and error category
- `errors/<category>/`: enlarged images of each test error, sorted by category

## 4. Other scripts

|Script|What it makes|
|-|-|
|`visualize_pipeline.py`|`pipeline_stages.png`|
|`check_dataset.py`|Dataset counts and split sizes|
|`check_border.py`|How many training ship blobs touch the border|
|`false_positive_analysis.py`|Feature plots for the saved false positives|
|`tp_fp_comparison.py`|Elongation comparison of true and false positives|

## 5. Files

- `pipeline.py`: all image processing and feature extraction
- `run.py`: the full experiment. the main file
