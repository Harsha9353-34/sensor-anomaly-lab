import contextlib
import io
import tempfile
import unittest
from pathlib import Path

import numpy as np

from sensorlab.__main__ import main
from sensorlab.core import demo, detect, read_csv


def encode(frame):
    return frame.to_csv(index=False).encode()


class Validation(unittest.TestCase):
    def test_structure(self):
        for data in (b"", b"timestamp,a,a", b"timestamp,x\n1,2,3", b"\xff",
                     encode(demo().head(31)), encode(demo().assign(flag=0))):
            with self.subTest(prefix=data[:30]), self.assertRaises(ValueError):
                read_csv(data)

    def test_values(self):
        for value in ("", "bad", "NaN", "inf"):
            frame = demo().astype({"current": object})
            frame.loc[2, "current"] = value
            with self.assertRaisesRegex(ValueError, "current.*3"):
                read_csv(encode(frame))

    def test_time(self):
        frame = demo()
        for invalid in (frame.iloc[::-1], frame.assign(timestamp="invalid"),
                        frame.assign(timestamp=frame.timestamp[0])):
            with self.assertRaises(ValueError):
                read_csv(encode(invalid))

    def test_constant(self):
        with self.assertRaisesRegex(ValueError, "vary"):
            read_csv(encode(demo()[["timestamp"]].assign(x=1)))


class Analysis(unittest.TestCase):
    def test_labels_never_used(self):
        self.assertEqual(encode(demo()), encode(demo()))
        frame = read_csv(encode(demo()))
        first = detect(frame)
        second = detect(frame.drop(columns="synthetic_event"))
        np.testing.assert_array_equal(first.score, second.score)
        self.assertTrue((first.flag == (first.score > 0)).all())
        self.assertTrue(first.loc[120, "flag"])
        self.assertIn("vibration", first.loc[120, "driver"])

    def test_sparse_sensor(self):
        frame = demo()[["timestamp"]].assign(x=0)
        frame.loc[100, "x"] = 20
        result = detect(read_csv(encode(frame)))
        self.assertTrue(np.isfinite(result.robust_z).all())
        self.assertEqual(result.loc[101, "driver"], "change x")

    def test_invalid_rate(self):
        for rate in (0, .51, float("nan")):
            with self.assertRaises(ValueError):
                detect(demo(), rate)

    def test_cli_preserves_files(self):
        with tempfile.TemporaryDirectory(dir=".") as folder, contextlib.redirect_stdout(io.StringIO()):
            source = Path(folder) / "sample.csv"
            output = Path(folder) / "report.csv"
            main(["demo", str(source)])
            main(["scan", str(source), str(output)])
            before = output.read_bytes()
            self.assertIn(b"score,flag,driver,robust_z", before)
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                main(["demo", str(output)])
            self.assertEqual(before, output.read_bytes())
