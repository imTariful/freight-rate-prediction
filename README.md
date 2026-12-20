# Freight Rate Prediction

This project predicts the total posted price in US dollars for **12,000 freight loads in November and December 2025**. It learns from 48,000 labeled loads from January through October and uses the same model to price a fixed route on each day of December.

Across three two-month backtests, the model reduced mean absolute error (MAE) by **56.9%**, from **$219.28 to $94.44 per load**. These are internal results. The challenge organizer holds the final November and December rates.

[Validation results](#validation-results) · [Run the project](#run-the-project) · [Generated files](#generated-files) · [Model design](#model-design)

## Validation results

Each backtest trains on all earlier months and predicts the next two. This matches the final forecast horizon and prevents later prices from influencing earlier predictions. Each fit learns its own missing-value replacements, city effects and route adjustments.

The baseline multiplies the load's distance by the median price per mile for that equipment type in the training window.

| Training period | Test period | Test loads | Baseline MAE | Model MAE | Median absolute error |
|---|---|---:|---:|---:|---:|
| Jan–Apr | May–Jun | 9,696 | $206.18 | $88.54 | $22.25 |
| Jan–Jun | Jul–Aug | 9,671 | $222.73 | $104.58 | $37.27 |
| Jan–Aug | Sep–Oct | 9,523 | $229.10 | $90.16 | $23.61 |

The overall MAE weights each window by its number of test loads. All 28,890 held-out loads count, including extreme prices. In September and October, the 90th percentile of absolute error was $84.73, but a few large misses pushed the mean above that threshold.

### How well does the model handle new cities?

Eight cities first appear in the final data, affecting 1,447 loads. To test this scenario, the pipeline removes all January–August trips involving Albany, Dallas, Lexington or Providence, then evaluates September–October trips involving those cities.

On those 1,064 loads, the model achieved **$111.56 MAE** versus **$254.22** for the baseline. This test overlaps the last backtest, so it is excluded from the overall MAE.

## Run the project

Use **Python 3.11** and Git. The [requirements file](requirements.txt) lists the supported versions of NumPy, pandas and Matplotlib.

### 1. Clone the repository

```sh
git clone https://github.com/imTariful/freight-rate-prediction.git
cd freight-rate-prediction
```

### 2. Add the challenge files

The public repository contains the solution code, tests and setup instructions. Copy the four CSVs and the original scorer from the challenge package into the paths below. Rename downloaded files to match these names exactly.

```text
freight-rate-prediction/
├── score.py
└── data/
    ├── train_test.csv
    ├── validation.csv
    ├── validation_predictions_template.csv
    └── december_chart_inputs.csv
```

> [!IMPORTANT]
> Use a working copy of `december_chart_inputs.csv`. The pipeline fills its `predicted_rate` column in place. Reruns replace previous predictions.

### 3. Create a virtual environment

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS or Linux**

```sh
python3.11 -m venv .venv
source .venv/bin/activate
```

### 4. Install dependencies, train and verify

Run these commands from the repository root with the environment active.

```sh
python -m pip install -r requirements.txt
python run.py
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
python -m unittest -v
```

[run.py](run.py) audits the inputs, runs the backtests, refits on all 48,000 labeled loads and writes both prediction files. The supplied scorer should accept **12,000 unique load IDs** and **31 December dates** before generating the chart.

Run the [integration tests](test_solution.py) after generating the files. They check ID alignment after shuffling, consistency between the chart and the fitted model, and predictions for missing inputs and unfamiliar cities.

## Generated files

| Path | Contents |
|---|---|
| `validation_predictions.csv` | One row per load in template order, with exactly `load_id,predicted_rate`. Rates are rounded to cents. |
| `data/december_chart_inputs.csv` | Daily estimates for a 32,000 lb dry van traveling 360 miles from Lexington to Fort Wayne. |
| `scorer_results/candidate_december.png` | The supplied scorer's chart for the fixed route. |
| `backtest.csv` | Baseline and model errors for each time window and the separate new-city test. |

## Model design

In the training data, trips of 500 miles or less had a median rate of **$2.50 per mile**. Trips over 1,500 miles had a median of **$1.95 per mile**. [FreightModel](model.py) fits a flexible distance curve to capture how the price per mile changes with trip length.

1. **Clean the inputs.** Treat negative weights as sign errors. Fill zero or missing weights with the training median by equipment type, falling back to the overall median. Fill missing market indices with the median from the last 28 training days.
2. **Estimate log dollars per mile.** Fit ridge regression with Huber loss to reduce the influence of extreme prices. Features include distance, weight, equipment, market index, coordinates, cities, weekday, time trend and quarter-end effects.
3. **Adjust for route history.** Pool journeys in both directions between a pair of cities. Give routes with fewer observations smaller corrections. Unseen routes receive zero correction, and coordinates still provide geographic information for new cities.
4. **Recover the total price.** Exponentiate the adjusted estimate and multiply by miles. Match each prediction to the template by `load_id`.

### Feature choices and limitations

- **Quote stability.** The correlation between `quote_signal` and distance shifted from −0.72 in January to +0.71 in April and nearly zero in August. The model excludes this unstable signal. Load IDs are used only for matching and validation.
- **December forecast.** The fixed route has no coordinates or market index. The model looks up the cities in training history and holds the market index at 0.95652. Only the date varies. With no earlier December in training, the model cannot isolate a December holiday effect.
