import contextlib
import io
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from sensorlab.__main__ import main
from sensorlab.core import MAX_BYTES, demo, detect, irregular, read_csv, temporal_features
from sensorlab.evaluation import evaluate


def parse(frame, gap=0):
    return read_csv(frame.to_csv(index=False).encode(), gap)


class Quality(unittest.TestCase):
    def test_bounded_fill(self):
        frame = demo().head(40)
        frame.loc[2:3, "temperature"] = np.nan
        frame.loc[3, "current"] = np.nan
        with self.assertRaisesRegex(ValueError, "row 4"):
            parse(frame, 1)
        clean = parse(frame, 2)
        self.assertEqual(clean.temperature[3], frame.temperature[1])
        self.assertEqual(clean.imputed[3], "temperature | current")
        self.assertEqual(clean.imputed[4], "")
        frame.loc[0, "current"] = np.nan
        with self.assertRaisesRegex(ValueError, "row 1"):
            parse(frame, 12)

    def test_bad_tokens_never_filled(self):
        for token in ("oops", "-inf", "1e999"):
            frame = demo().head(40).astype({"current": object})
            frame.loc[4, "current"] = token
            with self.assertRaisesRegex(ValueError, "current.*5"):
                parse(frame, 12)

    def test_limits_and_headers(self):
        with self.assertRaisesRegex(ValueError, "8 MiB"):
            read_csv(b"x" * (MAX_BYTES + 1))
        for name in ("raw_score", "imputed", "=formula", "threshold", "phase"):
            with self.assertRaises(ValueError):
                parse(demo().rename(columns={"current": name}))
        with self.assertRaises(ValueError):
            parse(demo().assign(synthetic_event="=bad"))
        with self.assertRaises(ValueError):
            parse(demo(), -1)

    def test_irregular(self):
        self.assertFalse(irregular(parse(demo())))
        self.assertTrue(irregular(parse(demo().drop(index=5))))


class Chronology(unittest.TestCase):
    def test_median_excludes_present(self):
        frame = pd.DataFrame({"x": [2., 4., 10., 50.]})
        features = temporal_features(frame, 2)
        self.assertEqual(features["residual", "x"].tolist(), [0, 2, 7, 43])

    def test_frozen_fit_and_causal_features(self):
        frame = parse(demo())
        first = detect(frame, baseline=100)
        frame.loc[200:, "temperature"] += 1000
        frame["synthetic_event"] = "normal"
        second = detect(frame, baseline=100)
        for key in ("threshold", "score", "driver", "robust_z", "flag", "reference"):
            pd.testing.assert_series_equal(first[key][:200], second[key][:200])
        np.testing.assert_allclose(first.score, first.raw_score - first.threshold)
        self.assertEqual(first.phase.value_counts().to_dict(), {"holdout": 620, "fit": 100})

    def test_invalid_splits(self):
        for kwargs in (dict(baseline=31), dict(baseline=720), dict(window=1)):
            with self.assertRaises(ValueError):
                detect(demo(), **kwargs)
        frame = demo()[["timestamp"]].assign(x=0)
        frame.loc[100, "x"] = 1
        with self.assertRaisesRegex(ValueError, "training"):
            detect(frame, baseline=90)

    def test_counts_and_delays(self):
        frame = demo().head(7).assign(
            phase=["fit"] + ["holdout"] * 6,
            flag=[True, False, True, False, True, False, False],
            synthetic_event=["normal", "drop", "drop", "rise", "normal", "drop", "normal"])
        metrics, events = evaluate(frame)
        self.assertEqual(metrics, dict(rows=6, tp=1, fp=1, fn=3, tn=1, precision=.5,
                                       recall=.25, events=3, detected=1, event_recall=1/3))
        self.assertEqual(events.delay_rows[0], 1)
        self.assertTrue(events.delay_rows[1:].isna().all())
        with self.assertRaisesRegex(ValueError, "cuts"):
            evaluate(frame.assign(synthetic_event="drop"))
        with self.assertRaises(ValueError):
            evaluate(frame.drop(columns="synthetic_event"))

    def test_empty_metrics(self):
        result = detect(demo().head(60), baseline=40)
        summary, events = evaluate(result.assign(flag=False))
        self.assertTrue(events.empty)
        for key in ("precision", "recall", "event_recall"):
            self.assertIsNone(summary[key])
        with self.assertRaises(ValueError):
            evaluate(result.assign(phase="batch"))

    def test_cli_evaluation(self):
        output = io.StringIO()
        with tempfile.TemporaryDirectory(dir=".") as folder, contextlib.redirect_stdout(output):
            src, dst = [Path(folder) / name for name in ("demo.csv", "scores.csv")]
            main(["demo", str(src)])
            main(["evaluate", str(src), str(dst), "--baseline", "100", "--window", "12"])
            self.assertIn("Synthetic holdout", output.getvalue())
            self.assertEqual(pd.read_csv(dst).phase.eq("holdout").sum(), 620)
