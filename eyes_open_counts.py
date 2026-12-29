"""
Feasibility check for selecting the analysed epochs from eyes-open stretches.

Eye state was not annotated. Blinks show that the eyes were open around them, so
this script counts, for each analysed child, how many usable 1-s epochs of the
WHOLE recording lie near blinks. No connectivity is computed: the selection rule
has to be fixed on these counts, before any group comparison.

Usable epochs lie outside breaks, recording edges, photic stimulation and
hyperventilation (autoclean.py). An epoch counts for
- near_<w>s: if a blink lies within w seconds of its middle;
- between_<w>s: if it has a blink both before and after it, at most w seconds
  apart (stricter: the eyes were open on both sides of the epoch).
Epochs are counted before Autoreject, so fewer will remain after artefact
rejection; ok_<rule> also requires a peak-to-peak amplitude below AMPLITUDE_UV in
the analysed band without blinks, as a rough stand-in for artefact rejection.
"""

import os
import multiprocessing

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from config import DATA_DIR, EPOCH_DURATION, L_FREQ, H_FREQ, FRONTAL_CHANNELS, SCALP_CHANNELS
from autoclean import load_raw, mark_breaks, mark_exclusions, usable_mask
from blinks import blink_times

NEAR_WINDOWS_S = [2, 5, 15]
BETWEEN_WINDOWS_S = [5, 10, 20]
AMPLITUDE_UV = 200.0
THRESHOLDS = [30, 50, 100]


def process_subject(sub_id: str, events: pd.DataFrame, bads: list[str]) -> dict:
    """
    Counts of usable epochs near blinks in one recording.

    Args:
        sub_id (str): Subject identifier.
        events (pd.DataFrame): Recording events of the subject.
        bads (list[str]): Electrodes interpolated in the pipeline.
    """
    raw = load_raw(sub_id)
    breaks = mark_breaks(raw)
    mark_exclusions(raw, breaks, events[events["event"] == "photic"], events[events["event"] == "hv"])
    if bads:
        raw.info["bads"] = bads
        raw.interpolate_bads(reset_bads=True)
    raw.filter(l_freq=L_FREQ, h_freq=H_FREQ, picks="all", verbose=False)
    raw.set_eeg_reference("average", projection=False, verbose=False)

    blinks = blink_times(raw)
    sfreq = raw.info["sfreq"]
    width = int(EPOCH_DURATION * sfreq)
    n = raw.n_times // width
    usable = usable_mask(raw)[: n * width].reshape(n, width).all(axis=1)
    middles = (np.arange(n) + 0.5) * EPOCH_DURATION

    # amplitude outside the electrodes that carry the blinks
    channels = [c for c in SCALP_CHANNELS if c not in FRONTAL_CHANNELS]
    x = raw.get_data(picks=channels)[:, : n * width].reshape(len(channels), n, width)
    clean = np.ptp(x, axis=2).max(axis=0) * 1e6 < AMPLITUDE_UV

    if blinks.size:
        i = np.searchsorted(blinks, middles)
        before = np.where(i > 0, middles - blinks[np.maximum(i - 1, 0)], np.inf)
        after = np.where(i < blinks.size, blinks[np.minimum(i, blinks.size - 1)] - middles, np.inf)
    else:
        before = after = np.full(n, np.inf)

    rules = {f"near_{w}s": np.minimum(before, after) <= w for w in NEAR_WINDOWS_S}
    rules |= {f"between_{w}s": before + after <= w for w in BETWEEN_WINDOWS_S}

    row = {"id": sub_id, "n_blinks": int(blinks.size), "usable": int(usable.sum()), "ok_usable": int((usable & clean).sum())}
    for name, rule in rules.items():
        row[name] = int((usable & rule).sum())
        row[f"ok_{name}"] = int((usable & clean & rule).sum())
    return row


if __name__ == "__main__":
    qc = pd.read_csv(os.path.join(DATA_DIR, "qc_summary.csv"))
    events = pd.read_csv(os.path.join(DATA_DIR, "recording_events.csv"))
    analysable = qc[~qc["excluded"]]

    rows = Parallel(n_jobs=min(8, multiprocessing.cpu_count()), backend="loky")(
        delayed(process_subject)(
            row.id,
            events[events["id"] == row.id],
            [c for c in str(row.bad_channels).split(";") if c and c != "nan"],
        )
        for row in analysable.itertuples()
    )

    df = pd.DataFrame(rows).merge(qc[["id", "group", "sex", "age"]], on="id")
    df.to_csv(os.path.join(DATA_DIR, "eyes_open_counts.csv"), index=False)

    rules = [c for c in df.columns if c.startswith("ok_")]
    print(df.groupby("group")[rules].median().T.to_string())
    for t in THRESHOLDS:
        print(f"\nChildren with at least {t} epochs")
        print((df[rules] >= t).groupby(df["group"]).sum().T.to_string())
