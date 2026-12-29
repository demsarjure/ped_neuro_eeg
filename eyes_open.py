"""
Second analysis on epochs near blinks (analysis_spec.md, Eyes-open epochs).

Eye state was not annotated, but blinks show that the eyes were open around
them. The preprocessing of autoclean.py is repeated with one change: only 1-s
epochs whose middle lies within WINDOW s of a blink (detector of blinks.py) are
candidates. Output is kept apart from that of the original epochs:
- cleaned epochs: derivatives/clean_eyes_open_<w>s (not public);
- data/qc_eyes_open_<w>s.csv, data/connectomes_eyes_open_<w>s/ and
  data/connectome_metrics_eyes_open_<w>s.csv (with posterior alpha power).

Usage: python eyes_open.py WINDOW [WINDOW ...]    (5 and, as a check, 15)
"""

import os
import shutil
import sys
import multiprocessing

import mne
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from config import DATA_DIR, DERIV_ROOT, L_FREQ, H_FREQ, SCALP_CHANNELS, BANDS
from autoclean import load_raw, mark_breaks, mark_exclusions, process_subject
from blinks import blink_times
from connectomes import connectome
from metrics import connectome_metrics
from pdr import epoch_spectrum, parameterise

mne.set_log_level("ERROR")


def epochs_root(window_s: int) -> str:
    """
    Directory of the cleaned epochs for a blink window.

    Args:
        window_s (int): Largest distance to a blink in seconds.
    """
    return f"{DERIV_ROOT}_eyes_open_{window_s}s"


def split_channels(value) -> list[str]:
    """
    Channel list of a semicolon-separated QC field.

    Args:
        value: The field (a string, or NaN if empty).
    """
    return [c for c in str(value).split(";") if c and c != "nan"]


def recording_blinks(sub_id: str, events: pd.DataFrame, bads: list[str]) -> np.ndarray:
    """
    Blink times (s) of a recording, on the data of the original pipeline before
    ICA, as in blinks.py and eyes_open_counts.py.

    Args:
        sub_id (str): Subject identifier.
        events (pd.DataFrame): Recording events of the subject.
        bads (list[str]): Electrodes interpolated in the original pipeline.
    """
    raw = load_raw(sub_id)
    breaks = mark_breaks(raw)
    mark_exclusions(raw, breaks, events[events["event"] == "photic"], events[events["event"] == "hv"])
    if bads:
        raw.info["bads"] = bads
        raw.interpolate_bads(reset_bads=True)
    raw.filter(l_freq=L_FREQ, h_freq=H_FREQ, picks="all", verbose=False)
    raw.set_eeg_reference("average", projection=False, verbose=False)

    return blink_times(raw)


def analyse(row: dict, events: pd.DataFrame, window_s: int) -> tuple[dict, dict | None]:
    """
    Preprocess one recording from the epochs near blinks and compute its
    connectome, metrics and alpha power. Returns the QC and the metrics (None if
    the recording is excluded).

    Args:
        row (dict): id, group, sex, age and bad_channels of the recording.
        events (pd.DataFrame): Recording events of the subject.
        window_s (int): Largest distance to a blink in seconds.
    """
    sub_id = row["id"]
    blinks = recording_blinks(sub_id, events, split_channels(row["bad_channels"]))
    qc = process_subject(sub_id, events, deriv_root=epochs_root(window_s), blinks=blinks, window_s=window_s)
    qc["n_blinks"] = int(blinks.size)
    if qc["excluded"]:
        return qc, None

    epochs = mne.read_epochs(
        os.path.join(epochs_root(window_s), f"sub-{sub_id}", "eeg", f"sub-{sub_id}_task-rest_desc-clean_epo.fif")
    )
    epochs.reorder_channels(SCALP_CHANNELS)
    con = connectome(epochs, *BANDS["alpha"])
    np.savetxt(
        os.path.join(
            DATA_DIR, f"connectomes_eyes_open_{window_s}s", row["group"], f"{sub_id}_alpha_task-rest_connectome_eeg.csv"
        ),
        con,
        delimiter=",",
    )
    f, psd = epoch_spectrum(epochs)

    return qc, {
        "id": sub_id,
        "group": row["group"],
        **connectome_metrics(con, set(qc["bad_channels"])),
        "alpha_adj_db": parameterise(f, psd, epochs.ch_names, float(row["age"]))["alpha_adj_db"],
        "n_epochs": qc["n_epochs"],
        "sex": row["sex"],
        "age": row["age"],
    }


if __name__ == "__main__":
    summary = pd.read_csv(os.path.join(DATA_DIR, "qc_summary.csv"))
    events = pd.read_csv(os.path.join(DATA_DIR, "recording_events.csv"))
    rows = summary.loc[~summary["excluded"], ["id", "group", "sex", "age", "bad_channels"]].to_dict("records")

    for window_s in [int(w) for w in sys.argv[1:]] or [5]:
        # start from empty directories so that no stale output remains
        for root in [epochs_root(window_s), os.path.join(DATA_DIR, f"connectomes_eyes_open_{window_s}s")]:
            shutil.rmtree(root, ignore_errors=True)
        for group in ["test", "control"]:
            os.makedirs(os.path.join(DATA_DIR, f"connectomes_eyes_open_{window_s}s", group))

        results = Parallel(n_jobs=min(16, multiprocessing.cpu_count()), backend="loky", verbose=5)(
            delayed(analyse)(row, events[events["id"] == row["id"]], window_s) for row in rows
        )

        qc = pd.DataFrame([r[0] for r in results])
        for column in ["bad_channels", "ica_excluded", "ica_protected"]:
            qc[column] = qc[column].map(lambda v: ";".join(map(str, v)) if isinstance(v, list) else "")
        qc = qc.drop(columns=["bad_channel_reasons", "channel_flagged_fraction"], errors="ignore")
        qc.to_csv(os.path.join(DATA_DIR, f"qc_eyes_open_{window_s}s.csv"), index=False)

        errors = qc.loc[qc["exclusion_reason"].str.startswith("error"), "id"].tolist()
        if errors:
            raise RuntimeError(f"Processing failed for {', '.join(errors)}")

        metrics = pd.DataFrame([r[1] for r in results if r[1] is not None])
        metrics.to_csv(os.path.join(DATA_DIR, f"connectome_metrics_eyes_open_{window_s}s.csv"), index=False)

        print(f"---> {window_s} s: {metrics.groupby('group').size().to_dict()} analysed")
        for r in qc[qc["excluded"]].itertuples():
            print(f"    - {r.id} excluded: {r.exclusion_reason}")
