"""Interactive review of one in-memory sensor dataset."""

import altair as alt
import pandas as pd
import streamlit as st

from sensorlab.core import RESERVED, demo, detect, irregular, read_csv
from sensorlab.evaluation import evaluate


def chart(rows, sensor):
    data = pd.DataFrame({"time": rows.timestamp, "reading": rows[sensor],
                         "margin": rows.score, "driver": rows.driver,
                         "flag": rows.flag, "filled": rows.imputed})
    base = alt.Chart(data).encode(
        x=alt.X("time:T", title=None, scale=alt.Scale(type="utc")),
        tooltip=[alt.Tooltip("time:T", format="%Y-%m-%d %H:%M:%S"),
                 "reading:Q", "margin:Q", "driver:N", "filled:N"])
    signal = base.encode(y=alt.Y("reading:Q", title=sensor, scale=alt.Scale(zero=False)))
    points = signal.transform_filter(alt.datum.flag).mark_circle(color="#d54b24", size=58)
    fills = signal.transform_filter(alt.datum.filled != "").mark_point(
        shape="square", size=95, color="#8455be")
    line = signal.mark_line(color="#087F76")
    score = base.mark_bar().encode(
        y=alt.Y("margin:Q", title="Score"),
        color=alt.condition(alt.datum.flag, alt.value("#d54b24"), alt.value("#90aabc")))
    zoom = alt.selection_interval(bind="scales", encodings=["x"])
    combined = alt.vconcat((line + fills + points).add_params(zoom).properties(height=245),
                           score.properties(height=110)).resolve_scale(x="shared")
    st.altair_chart(combined, width="stretch")


def report(result):
    st.subheader("Synthetic holdout")
    st.caption("Full holdout before filters. One flag anywhere in a labeled run counts as a hit.")
    try:
        summary, events = evaluate(result)
    except ValueError as exc:
        st.warning(str(exc))
        return
    cols = st.columns(3)
    for col, key in zip(cols, ["precision", "recall", "event_recall"]):
        value = summary[key]
        col.metric(key.replace("_", " ").title(), "Undefined" if value is None else f"{value:.1%}")
    st.text("   ".join(f"{k.upper()} {summary[k]}" for k in ("tp", "fp", "fn", "tn")))
    st.dataframe(events, hide_index=True)


st.set_page_config(page_title="Sensor Anomaly Lab", layout="wide")
st.title("Sensor Anomaly Lab")
st.sidebar.header("Data & model")
st.sidebar.caption("Hosted sessions send files to the server. Use non-sensitive data only.")
upload = st.sidebar.file_uploader("CSV or built-in demo", type="csv")
gap = st.sidebar.number_input("Forward fill limit (rows)", 0, 12, 0)
rate = st.sidebar.slider("Target flags in fit data (%)", 0.5, 15.0, 2.0, .5)
window = st.sidebar.number_input("Trailing median window", 2, 128, 12)
raw = upload.getvalue() if upload is not None else demo().to_csv(index=False).encode()
try:
    frame = read_csv(raw, gap)
except ValueError as exc:
    st.error(str(exc))
    st.stop()

synthetic = "synthetic_event" in frame
if synthetic:
    st.info("Synthetic data · Labels are excluded from fitting. Enable holdout for evaluation.")
if irregular(frame):
    st.warning("Uneven sampling. All changes, windows and delays count rows.")
baseline = None
if len(frame) > 32 and st.sidebar.checkbox("Chronological holdout"):
    baseline = st.sidebar.number_input("Training rows", 32, len(frame)-1, min(100, len(frame)-1))
try:
    result = detect(frame, rate / 100, window=window, baseline=baseline)
except ValueError as exc:
    st.error(str(exc))
    st.stop()

review = result[result.phase != "fit"]
st.sidebar.header("Review")
sensor = st.sidebar.selectbox("Inspect sensor", [c for c in frame if c not in RESERVED])
start, end = 1, len(review)
if end > 1:
    start, end = st.sidebar.slider("Review row range", 1, end, (1, end))
view = review.iloc[start-1:end]
st.caption(f"{view.timestamp.iloc[0]} to {view.timestamp.iloc[-1]} · UTC")
cols = st.columns(4)
for col, label, value in zip(cols, ["In view", "Flagged", "Filled rows", "Fit threshold"],
                             [len(view), int(view.flag.sum()), int(view.imputed.ne("").sum()),
                              f"{view.threshold.iloc[0]:.4f}"]):
    col.metric(label, value)
st.caption("Orange dots mark multivariate flags. Purple squares mark rows with any fill. "
           "Hover for details or scroll to zoom. Positive scores exceed the threshold.")
chart(view, sensor)
st.subheader("Review queue")
st.caption("Driver is the strongest standardized deviation from the fit reference. "
           "It may differ from the feature that led the forest to isolate a row.")
flags_only = st.checkbox("Flagged only", value=True)
drivers = st.multiselect("Filter by driver", sorted(view.driver.unique()))
queue = view[view.flag] if flags_only else view
if drivers:
    queue = queue[queue.driver.isin(drivers)]
queue = queue.sort_values("score", ascending=False)
st.dataframe(queue, hide_index=True)
prefix = "synthetic-" if synthetic else ""
left, right = st.columns(2)
left.download_button(f"Export queue ({len(queue)})", queue.to_csv(index=False).encode(),
                     prefix + "queue.csv", "text/csv", disabled=queue.empty)
right.download_button("Export all readings", result.to_csv(index=False).encode(),
                      prefix + "results.csv", "text/csv")
if synthetic and baseline:
    report(result)
