"""Evaluate a frozen chronological split without using labels for fitting."""

import pandas as pd


def evaluate(result):
    """Return point metrics and one record per contiguous labeled event."""
    if "synthetic_event" not in result or not result.phase.eq("holdout").any():
        raise ValueError("Evaluation requires synthetic_event and a chronological holdout.")
    test = result.loc[result.phase.eq("holdout")]
    labels = test.synthetic_event
    if result.synthetic_event.iloc[len(result) - len(test) - 1] == labels.iloc[0] != "normal":
        raise ValueError("Baseline cuts through an event. Choose a different split.")
    actual = labels.ne("normal")
    hits = int((actual & test.flag).sum())
    predicted = int(test.flag.sum())
    positives = int(actual.sum())
    events = []
    for _, run in test.groupby(labels.ne(labels.shift()).cumsum()):
        label = run.synthetic_event.iloc[0]
        if label == "normal":
            continue
        delays = run.flag.to_numpy().nonzero()[0]
        events.append((label, run.timestamp.iloc[0], len(run), int(run.flag.sum()),
                       int(delays[0]) if len(delays) else None))
    table = pd.DataFrame(events, columns=["event", "start", "rows", "hits", "delay_rows"])
    detected = int(table.hits.gt(0).sum())
    summary = dict(rows=len(test), tp=hits, fp=predicted - hits, fn=positives - hits,
                   tn=len(test) - positives - predicted + hits,
                   precision=hits / predicted if predicted else None,
                   recall=hits / positives if positives else None,
                   events=len(events), detected=detected,
                   event_recall=detected / len(events) if events else None)
    return summary, table
