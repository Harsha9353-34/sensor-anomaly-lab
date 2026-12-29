# Sensor Anomaly Lab

Investigate unusual readings in multichannel equipment, utility or environmental
time series. A shared Python pipeline powers the CLI and Streamlit dashboard.
The built-in example simulates a machine. No API keys or external datasets are needed.

## Run locally

From the repository root, use Python 3.13 for the tested dashboard environment.
For a fresh virtual environment, activate it and run
`python -m pip install -r requirements.txt`. Skip installation when dependencies
are available. For just the CLI, `python -m pip install -e .` supports Python 3.10+.

```sh
python -m sensorlab demo synthetic.csv
python -m sensorlab scan synthetic.csv review.csv --rate 0.02
python -m sensorlab evaluate synthetic.csv holdout.csv --baseline 100 --window 12
python -m streamlit run dashboard.py --server.address 127.0.0.1
```

Use fresh output names. The CLI never overwrites an existing file.
For an unlabeled series with a known reference period and short gaps, try
`python -m sensorlab scan readings.csv scored.csv --baseline 500 --max-gap 2`.

## Explore the demo

Enable **Chronological holdout** and leave training at 100 rows. Choose
temperature and zoom around January 2 at 18:30 UTC to investigate the drift.
Orange points show flags across all sensors. Purple squares mark any filled row.
Use the row range to change the chart and queue, then filter the queue by driver
or include unflagged readings. Chart zoom alone leaves exports unchanged.
Export the ranked queue or every chronological row including training data.
Evaluation always uses the entire holdout.

## CSV contract

Example excerpt (synthetic)

```csv
timestamp,temperature,current,vibration
2025-01-01T00:00:00Z,40.1,8.0,0.98
2025-01-01T00:05:00Z,40.2,8.1,1.02
```

- Comma-delimited UTF-8, up to 8 MiB, 32 to 50,000 rows and 1 to 32 numeric
  sensors. Use unique printable headers of at most 80 characters without
  surrounding spaces or leading formula characters. Avoid report column names.
- Use strictly increasing ISO 8601 `timestamp` values. Naive times assume UTC.
  Duplicate instants fail validation. Uneven intervals trigger a warning.
  No timestamps are inserted. All windows and delays count observations.
- Remove IDs, targets and metadata. Only `synthetic_event` is recognized as a
  label. Use exactly `normal` for negatives and short names such as `drop` for
  events. Including this column identifies the entire file as synthetic.
- Blank cells, NA, NaN and null (case insensitive) fail by default.
  `--max-gap N` carries the last observed value forward for up to N consecutive
  rows per sensor (0–12). Leading and longer gaps fail. The `imputed` column
  names affected sensors. Malformed numbers and infinities always fail.
  Filling can mask faults and create artificial jumps when readings resume.

## How to interpret a flag

Isolation Forest (150 trees, seed 42) uses each sensor's level, signed one-step
change and residual from the median of the preceding 12 readings
(`--window` accepts 2–128). Early windows use available history. The first
change and residual are zero. Unusual combinations tend to isolate quickly.

- **raw_score** is the negative scikit-learn score_samples value.
  **threshold** is the negative fitted offset. **score** equals raw_score minus
  threshold. A positive margin sets **flag**. Scores are relative, not probabilities.
- **driver** names the feature with the largest absolute standardized deviation.
  Compare **feature_value** to **reference**, its training median.
  **robust_z** is the signed difference divided by 1.4826 times the training
  median absolute deviation. Zero scales fall back to population standard deviation.
  Constant features contribute zero. This clue cannot explain every tree interaction.
- **phase** is batch by default. Batch scanning fits and scores the same data.
  With `--baseline N`, the first N rows (at least 32, with variation) are fit
  rows. All later rows are holdout. Only fit rows determine the forest, threshold
  and explanation statistics. Holdout features use current and earlier observations.
  `--rate` sets the training tail fraction (0 to 0.5, excluding zero). Ties,
  rounding and changing conditions affect actual counts.

## Synthetic evaluation

The seeded demo has 720 five-minute rows with a spike, drop and gradual drift.
The command above fixes the first 100 rows as the baseline before all injections.
Labels never enter model features or threshold selection. The remaining 620
rows produced these results locally with the pinned direct dependencies.

| Synthetic holdout | Result |
| --- | ---: |
| True positives / false positives | 9 / 21 |
| False negatives / true negatives | 36 / 554 |
| Point precision / recall | 30% / 20% |
| Events touched | 3 of 3 |
| First flag delay in rows (spike / drop / drift) | 0 / 0 / 11 |

An event is a consecutive run of one non-normal label. One flag inside a run
counts as a hit. The delay starts at zero. Missed events have no delay.
No grace period applies. Undefined ratios are null. Evaluation rejects a split
through a labeled run. All test rows, including filled rows, count.
The model missed most positive readings despite touching each event.
These figures describe one simulation only. Choose the baseline and parameters
before reviewing test outcomes. Repeated tuning on this example needs a fresh
test series for an independent estimate.

## Future Streamlit deployment

1. Prepare a repository with `dashboard.py`, `sensorlab/`, `requirements.txt`
   and `.streamlit/config.toml` at the root. Include the license and tests.
   Exclude private data, credentials and generated reports.
2. Use Python 3.13 and the root requirements file. Direct versions are pinned.
   Transitive dependencies and host images can vary. Run the tests below and
   the local launch command before release.
3. For a future Streamlit Community Cloud app, select the repository and branch,
   set the entry point to `dashboard.py` and select Python 3.13. No application
   secrets are required. Verify the dependency build and demo before sharing.
4. Check the 8 MiB upload limit, holdout metrics and both downloads with
   synthetic inputs. Hosted files travel to the server. Use non-sensitive data.
   The app processes uploads in memory and retrains on widget changes.

## Limits and contributing

A short or contaminated baseline can miss operating cycles. Persistent changes
can enter the moving median. Constant training channels give the forest no
splits. There is no explicit seasonality model, streaming service or real-world
validation. Large concurrent sessions can consume substantial memory and CPU.

Run `python -m unittest discover -s tests -v`. Dashboard tests skip when optional
dependencies are absent. Keep data handling and scoring in `sensorlab/`.
Include a synthetic regression case and update the CSV contract or example
results when behavior changes. Keep private readings out of commits.

MIT license.
