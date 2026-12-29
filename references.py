"""
Connectivity with other references (analysis_spec.md, Other references).

The cleaned epochs (common average reference) are re-referenced, and the
alpha-band connectome, its metrics and posterior alpha power are recomputed:
- rest: reference electrode standardisation technique (Yao 2001), from a
  spherical head model;
- csd: surface Laplacian (current source density, spherical splines; Perrin et
  al. 1989), which needs no reference.
The common average is recomputed as well, as a check against the original.
Linked ears are not used: A1 and A2 were not connected in most recordings. They
are part of the simulation only (reference_simulation.py).

Usage: python references.py original eyes_open_5s
"""

import os
import shutil
import sys
import multiprocessing

import mne
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from config import DATA_DIR, DERIV_ROOT, SFREQ, SCALP_CHANNELS, BANDS
from connectomes import connectome
from eyes_open import split_channels
from metrics import connectome_metrics
from pdr import epoch_spectrum, parameterise

mne.set_log_level("ERROR")

REFERENCES = ["average", "rest", "csd"]
# epoch sets: cleaned epochs and their quality control
EPOCH_SETS = {
    "original": (DERIV_ROOT, "qc_summary.csv"),
    "eyes_open_5s": (f"{DERIV_ROOT}_eyes_open_5s", "qc_eyes_open_5s.csv"),
}


def scalp_info() -> mne.Info:
    """
    The 19 scalp electrodes at their standard 10-20 positions.
    """
    info = mne.create_info(SCALP_CHANNELS, SFREQ, "eeg")
    info.set_montage(mne.channels.make_standard_montage("standard_1020"))
    return info


def rest_forward(info: mne.Info) -> mne.Forward:
    """
    Forward solution for REST: a spherical head model with a grid of dipoles
    (the settings of the MNE-Python REST example).

    Args:
        info (mne.Info): The scalp electrodes.
    """
    sphere = mne.make_sphere_model("auto", "auto", info)
    src = mne.setup_volume_source_space(sphere=sphere, exclude=30.0, pos=15.0)
    return mne.make_forward_solution(info, trans=None, src=src, bem=sphere)


def rereference(
    data: np.ndarray, reference: str, info: mne.Info, forward: mne.Forward, ears: np.ndarray | None = None
) -> np.ndarray:
    """
    Re-reference epochs, epochs x channels x samples (V).

    Args:
        data (np.ndarray): Average-referenced epochs of the scalp channels.
        reference (str): One of REFERENCES, or "ears" (simulation).
        info (mne.Info): The scalp electrodes.
        forward (mne.Forward): Forward solution for REST.
        ears (np.ndarray | None): Mean of the ear electrodes minus the common
            average, epochs x samples.
    """
    if reference == "average":
        return data
    if reference == "ears":
        return data - ears[:, None, :]

    epochs = mne.EpochsArray(data, info, verbose=False)
    if reference == "rest":
        epochs.set_eeg_reference("REST", forward=forward)
    elif reference == "csd":
        epochs = mne.preprocessing.compute_current_source_density(epochs)
    else:
        raise ValueError(reference)
    return epochs.get_data()


def process_subject(row: dict, epoch_set: str) -> list[dict]:
    """
    Metrics of one recording with every reference.

    Args:
        row (dict): id, group, sex, age and bad_channels of the recording.
        epoch_set (str): One of EPOCH_SETS.
    """
    sub_id = row["id"]
    epochs = mne.read_epochs(
        os.path.join(EPOCH_SETS[epoch_set][0], f"sub-{sub_id}", "eeg", f"sub-{sub_id}_task-rest_desc-clean_epo.fif")
    )
    epochs.reorder_channels(SCALP_CHANNELS)
    data = epochs.get_data()
    bads = split_channels(row["bad_channels"])
    info = scalp_info()
    forward = rest_forward(info)

    out = []
    for reference in REFERENCES:
        x = mne.EpochsArray(rereference(data, reference, info, forward), info, events=epochs.events)
        con = connectome(x, *BANDS["alpha"])
        if reference != "average":
            np.savetxt(
                os.path.join(
                    DATA_DIR, "connectomes_references", epoch_set, reference, row["group"],
                    f"{sub_id}_alpha_task-rest_connectome_eeg.csv",
                ),
                con,
                delimiter=",",
            )
        f, psd = epoch_spectrum(x)
        out.append(
            {
                "epochs": epoch_set,
                "reference": reference,
                "id": sub_id,
                "group": row["group"],
                **connectome_metrics(con, set(bads)),
                "alpha_adj_db": parameterise(f, psd, x.ch_names, float(row["age"]))["alpha_adj_db"],
                "sex": row["sex"],
                "age": row["age"],
            }
        )
    return out


if __name__ == "__main__":
    demographics = pd.read_csv(os.path.join(DATA_DIR, "qc_summary.csv"))[["id", "sex", "age"]]
    rows = []
    for epoch_set in sys.argv[1:] or ["original"]:
        shutil.rmtree(os.path.join(DATA_DIR, "connectomes_references", epoch_set), ignore_errors=True)
        for reference in REFERENCES[1:]:
            for group in ["test", "control"]:
                os.makedirs(os.path.join(DATA_DIR, "connectomes_references", epoch_set, reference, group))

        qc = pd.read_csv(os.path.join(DATA_DIR, EPOCH_SETS[epoch_set][1]))
        qc = qc.loc[~qc["excluded"], ["id", "group", "bad_channels"]].merge(demographics, on="id")
        results = Parallel(n_jobs=min(16, multiprocessing.cpu_count()), backend="loky", verbose=5)(
            delayed(process_subject)(row, epoch_set) for row in qc.to_dict("records")
        )
        rows += [r for result in results for r in result]

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(DATA_DIR, "connectome_metrics_references.csv"), index=False)

    # the recomputed common average must equal the original connectomes
    if "original" in set(df["epochs"]):
        original = pd.read_csv(os.path.join(DATA_DIR, "connectome_metrics_alpha.csv")).set_index("id")["lh_rh"]
        check = df[(df["epochs"] == "original") & (df["reference"] == "average")].set_index("id")["lh_rh"]
        print("Largest deviation from the original IHS:", float((check - original).abs().max()))
    print(df.groupby(["epochs", "reference", "group"]).size())
