# Freight rate prediction

Estimate the posted price of each load in dollars. The pipeline uses an additive
model for log dollars per mile and evaluates it on later dates before refitting
on all labeled history.

## Reproduce

Use Python 3.11. From the repository root, add the four CSVs and the original
scorer from the challenge package. These are local inputs and stay out of Git.

```text
score.py
data/
  train_test.csv
  validation.csv
  validation_predictions_template.csv
  december_chart_inputs.csv
```

Create and activate a virtual environment.

```bash
python -m venv .venv
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
# macOS or Linux, use this activation command instead
# source .venv/bin/activate
```

Then run the following from the repository root.

```bash
python -m pip install -r requirements.txt
python run.py
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
python -m unittest -v
```

`run.py` writes `backtest.csv` and `validation_predictions.csv`. It updates
`predicted_rate` in the **working copy** of `data/december_chart_inputs.csv`
in place. Reruns ignore previous predictions. The supplied scorer checks both
files and writes `scorer_results/candidate_december.png`. The organizer retains
the final labels. Tests use the local inputs and generated outputs.

## Validation

Each expanding training window begins in January. The next two full months
form the test window, matching the forecast horizon. All held-out rows count
toward the metrics. The baseline multiplies distance by the training median
dollars per mile for that equipment. A separate test removes every sixteenth
city alphabetically from both ends of training routes and evaluates later
loads involving those cities. This subset overlaps the last time window.

The output includes mean, median and 90th percentile absolute error in dollars,
root mean squared error in dollars, mean absolute percentage error, and the
percentage of estimates within 5% of the observed rate. Backtests guided model
development and are internal estimates.

## Model

- `model.py` uses piecewise linear distance and weight terms, equipment, market
  index, coordinates, shared city effects and calendar features. A linear time
  trend and equipment-specific quarter-end terms can extend past training.
- Iteratively reweighted ridge regression limits the influence of extreme
  prices. Each city pair shares a small residual adjustment in both directions.
  Four zero-residual observations shrink sparse estimates. New pairs receive
  zero adjustment and new cities use their coordinates.
- Negative weights are treated as sign errors. Training equipment medians fill
  missing weights. The last 28 training days supply the median market index
  when absent. The fixed December rows also use training city coordinates.
- The quote signal changes its relationship to distance across months.
  Neither this unstable field nor load identifiers enter the model.
- `run.py` estimates preprocessing values separately for each training window.
  It matches final rates to the template by ID and rounds once to cents.
