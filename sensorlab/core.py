"""CSV contract, synthetic fixture and deterministic batch scoring."""

import csv
import io

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

RESERVED = {"timestamp", "synthetic_event", "score", "flag", "driver", "robust_z",
            "imputed", "raw_score", "threshold", "feature_value", "reference", "phase"}
MAX_BYTES = 8 * 1024 * 1024


def demo(seed=42):
    """Simulate a machine with three sensors and known disturbances."""
    rng = np.random.default_rng(seed)
    n = 720
    cycle = np.sin(np.arange(n) * 2 * np.pi / 144)
    frame = pd.DataFrame({
        "timestamp": pd.date_range("2025-01-01", periods=n, freq="5min", tz="UTC"),
        "temperature": 40 + 2 * cycle + rng.normal(0, .25, n),
        "current": 8 + cycle + rng.normal(0, .15, n),
        "vibration": rng.normal(1, .06, n),
        "synthetic_event": "normal",
    })
    frame.loc[120, "vibration"] += 4
    frame.loc[120, "synthetic_event"] = "spike"
    frame.loc[300:313, "current"] -= 5
    frame.loc[300:313, "synthetic_event"] = "drop"
    frame.loc[510:539, "temperature"] += np.linspace(0, 12, 30)
    frame.loc[510:539, "synthetic_event"] = "drift"
    return frame.round(4)


def read_csv(data: bytes, max_gap=0):
    """Parse UTF-8 bytes without silently renaming duplicates or dropping fields."""
    if len(data) > MAX_BYTES:
        raise ValueError("CSV exceeds 8 MiB.")
    if not isinstance(max_gap, int) or not 0 <= max_gap <= 12:
        raise ValueError("Maximum fill gap must be 0 to 12 rows.")
    try:
        rows = csv.reader(io.StringIO(data.decode("utf-8-sig"), newline=""), strict=True)
        header = next(rows, [])
        if "timestamp" not in header:
            raise ValueError("Include a timestamp column.")
        if len(set(header)) != len(header) or any(not h or h != h.strip() for h in header):
            raise ValueError("Use unique, nonempty headers without surrounding spaces.")
        if any(len(h) > 80 or not h.isprintable() or h[0] in "=+-@" for h in header):
            raise ValueError("Use printable headers up to 80 characters without formula prefixes.")
        sensors = [h for h in header if h not in ("timestamp", "synthetic_event")]
        if not 1 <= len(sensors) <= 32 or RESERVED.intersection(sensors):
            raise ValueError(f"Use 1 to 32 sensors. Reserved names: {sorted(RESERVED)}")
        records = []
        for row in rows:
            if len(row) != len(header):
                raise ValueError(f"Wrong field count near line {rows.line_num}.")
            if len(records) >= 50000:
                raise ValueError("Maximum 50000 readings.")
            records.append(row)
    except (csv.Error, UnicodeError) as exc:
        raise ValueError(f"Expected UTF-8 CSV. {exc}") from exc

    frame = pd.DataFrame(records, columns=header)
    if len(frame) < 32:
        raise ValueError("Provide at least 32 readings.")
    times = pd.to_datetime(frame.timestamp, format="ISO8601", errors="coerce", utc=True)
    if times.isna().any():
        raise ValueError("Use valid ISO 8601 timestamps.")
    if times.duplicated().any():
        raise ValueError("Duplicate timestamp after UTC conversion.")
    if not times.is_monotonic_increasing:
        raise ValueError("Sort timestamps in ascending order.")
    frame["timestamp"] = times
    if "synthetic_event" in frame:
        valid = frame.synthetic_event.str.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_ .-]{0,63}")
        if not valid.all():
            raise ValueError("Use normal or short event names in synthetic_event.")
    filled = pd.Series("", index=frame.index)
    for name in sensors:
        cells = frame[name].str.strip()
        missing = cells.str.lower().isin(["", "na", "nan", "null"])
        values = pd.to_numeric(cells, errors="coerce").astype(float)
        bad = ~np.isfinite(values) & ~missing
        if bad.any():
            raise ValueError(f"{name} needs a finite number at data row {bad.idxmax()+1}.")
        if max_gap:
            values = values.ffill(limit=max_gap)
        if values.isna().any():
            row = values.isna().idxmax() + 1
            raise ValueError(f"{name} missing at data row {row}. Cannot fill from prior values "
                             f"with gap limit {max_gap}.")
        filled.loc[missing] += name + " | "
        frame[name] = values
    if frame[sensors].nunique().max() == 1:
        raise ValueError("At least one sensor must vary.")
    frame["imputed"] = filled.str.removesuffix(" | ")
    return frame


def irregular(frame):
    times = frame.timestamp.astype("int64").tolist()
    return len({b - a for a, b in zip(times, times[1:])}) > 1


def temporal_features(frame, window):
    """Only current and preceding values enter a row's features."""
    if not isinstance(window, int) or not 2 <= window <= 128:
        raise ValueError("Window must be 2 to 128 readings.")
    values = frame[[c for c in frame if c not in RESERVED]]
    if not np.isfinite(values.to_numpy()).all() or values.abs().max().max() > 1e30:
        raise ValueError("Rescale extreme sensor values before analysis.")
    prior = values.shift().rolling(window, min_periods=1).median()
    return pd.concat({
        "level": values,
        "change": values.diff().fillna(0),
        "residual": (values - prior).fillna(0),
    }, axis=1)


def detect(frame, rate=.02, seed=42, *, window=12, baseline=None):
    """Fit on the full batch or an explicit prefix and score every row."""
    if not 0 < rate <= .5:
        raise ValueError("Rate must be greater than zero and at most 0.5.")
    if baseline is not None and not 32 <= baseline < len(frame):
        raise ValueError("Baseline needs at least 32 rows and must leave a holdout.")
    features = temporal_features(frame, window)
    matrix = features.to_numpy()
    train = matrix[:baseline]
    if not np.ptp(train, axis=0).any():
        raise ValueError("At least one sensor must vary during training.")
    model = IsolationForest(n_estimators=150, contamination=rate, random_state=seed,
                            n_jobs=1).fit(train)
    raw = -model.score_samples(matrix)
    threshold = -model.offset_
    scores = raw - threshold

    center = np.median(train, axis=0)
    scale = 1.4826 * np.median(np.abs(train - center), axis=0)
    scale = np.where(scale > 0, scale, train.std(axis=0))
    # A constant training feature has no measurable standardized deviation.
    z = np.divide(matrix - center, scale, out=np.zeros_like(matrix), where=scale > 0)
    winners = np.abs(z).argmax(axis=1)
    index = np.arange(len(frame)), winners
    names = np.array([" ".join(pair) for pair in features.columns])
    phase = "batch" if baseline is None else np.where(index[0] < baseline, "fit", "holdout")
    return frame.assign(score=scores, flag=scores > 0, driver=names[winners],
                        robust_z=z[index], feature_value=matrix[index],
                        reference=center[winners], raw_score=raw, threshold=threshold,
                        phase=phase)
