"""
Simulation of the 19-channel montage (analysis_spec.md, Other references).

Recordings are simulated from dipoles in a spherical head model, so that the
true coupling between sources is known, and analysed with the same connectome
code and references as the data. It asks, for each reference:
1. independent sources: does volume conduction or the reference alone produce
   interhemispheric strength (IHS)?
2. zero-lag coupling: the same for sources coupled without a lag (dbWPLI is
   designed not to see them);
3. lagged coupling between the hemispheres: is it found?
4. weaker lagged coupling: is the difference to 3 recovered?
5. coupling as in 3, but weaker alpha rhythm: does IHS fall although the
   coupling is unchanged?
"""

import os
import multiprocessing

import mne
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from config import DATA_DIR, SFREQ, SCALP_CHANNELS, EAR_CHANNELS, BANDS, N_EPOCHS, SEED, L_FREQ, H_FREQ
from connectomes import connectome
from metrics import connectome_metrics
from pdr import epoch_spectrum, parameterise
from references import rereference, rest_forward, scalp_info

mne.set_log_level("ERROR")

N_RECORDINGS = 200
# cortical sources: radial dipoles on the upper part of a sphere
N_BACKGROUND = 100
N_PAIRS = 5
SOURCE_RADIUS = 0.8
# share of a coupled source's alpha rhythm that it shares with its partner
COUPLING = 0.42
COUPLING_WEAK = 0.21
# lag between coupled sources, as phase at 10 Hz (radians), drawn per pair
LAG_RANGE = (np.pi / 8, np.pi / 2)
# amplitude of the alpha rhythm relative to the 1/f activity of the same source
ALPHA_SNR = 1.55
ALPHA_SNR_WEAK = 0.5
# Coupling and alpha amplitude were set on separate seeds so that the lagged
# coupling scenario has about the mean IHS (0.024) and alpha power (4.5 dB) of the
# control children with the common average, and the weaker alpha rhythm about the
# alpha power of the CTNNB1 children (1.1 dB).
# sensor noise, SD relative to the mean SD of the scalp channels
SENSOR_NOISE = 0.05

# scenario: (coupling, zero lag, alpha amplitude)
SCENARIOS = {
    "independent": (0.0, False, ALPHA_SNR),
    "zero-lag coupling": (COUPLING, True, ALPHA_SNR),
    "lagged coupling": (COUPLING, False, ALPHA_SNR),
    "weaker lagged coupling": (COUPLING_WEAK, False, ALPHA_SNR),
    "lagged coupling, weaker alpha": (COUPLING, False, ALPHA_SNR_WEAK),
}


def coloured(rng: np.random.Generator, n: int, gain: np.ndarray) -> np.ndarray:
    """
    Gaussian noise with a given amplitude spectrum, as complex Fourier
    coefficients (n x frequencies).

    Args:
        rng (np.random.Generator): Random number generator.
        n (int): Number of signals.
        gain (np.ndarray): Amplitude at each frequency.
    """
    return (rng.standard_normal((n, gain.size)) + 1j * rng.standard_normal((n, gain.size))) * gain


def to_time(spectrum: np.ndarray, n_times: int) -> np.ndarray:
    """
    Time series with unit SD on average from Fourier coefficients.

    Args:
        spectrum (np.ndarray): Fourier coefficients, signals x frequencies.
        n_times (int): Number of samples.
    """
    x = np.fft.irfft(spectrum, n=n_times)
    return x / x.std(axis=1, keepdims=True)


def gain_matrix(info: mne.Info, positions: np.ndarray, sphere: mne.bem.ConductorModel) -> np.ndarray:
    """
    Potentials (against infinity) of radial dipoles, channels x sources.

    Args:
        info (mne.Info): Electrodes.
        positions (np.ndarray): Unit vectors from the centre of the sphere.
        sphere (mne.bem.ConductorModel): Head model.
    """
    rr = sphere["r0"] + positions * SOURCE_RADIUS * sphere["layers"][0]["rad"]
    src = mne.setup_volume_source_space(pos={"rr": rr, "nn": positions}, sphere=sphere, mindist=0.0)
    forward = mne.make_forward_solution(info, trans=None, src=src, bem=sphere)
    if forward["nsource"] != len(positions):
        raise RuntimeError("Sources were dropped from the forward solution")
    leadfield = forward["sol"]["data"].reshape(len(info["ch_names"]), len(positions), 3)
    return np.einsum("csk,sk->cs", leadfield, positions)


def random_directions(rng: np.random.Generator, n: int) -> np.ndarray:
    """
    Random unit vectors above the level of the ears.

    Args:
        rng (np.random.Generator): Random number generator.
        n (int): Number of directions.
    """
    out = np.empty((0, 3))
    while len(out) < n:
        v = rng.standard_normal((4 * n, 3))
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        out = np.vstack([out, v[v[:, 2] > -0.2]])
    return out[:n]


def simulate(seed: int) -> list[dict]:
    """
    One recording per scenario, from the same head, sources and noise.

    Args:
        seed (int): Seed.
    """
    rng = np.random.default_rng(seed)
    names = SCALP_CHANNELS + EAR_CHANNELS
    info = mne.create_info(names, SFREQ, "eeg")
    info.set_montage(mne.channels.make_standard_montage("standard_1020"))
    scalp = scalp_info()
    forward = rest_forward(scalp)
    sphere = mne.make_sphere_model("auto", "auto", scalp)

    # pairs: one source in each hemisphere (not at the midline), and background
    left = random_directions(rng, 40 * N_PAIRS)
    left = left[left[:, 0] < -0.3][:N_PAIRS]
    right = random_directions(rng, 40 * N_PAIRS)
    right = right[right[:, 0] > 0.3][:N_PAIRS]
    gain = gain_matrix(info, np.vstack([left, right, random_directions(rng, N_BACKGROUND)]), sphere)
    # every source has the same mean amplitude at the scalp
    gain /= np.abs(gain[: len(SCALP_CHANNELS)]).mean(axis=0)

    width = int(SFREQ)
    n_times = N_EPOCHS * width
    f = np.fft.rfftfreq(n_times, 1 / SFREQ)
    band = (f >= L_FREQ) & (f <= H_FREQ)
    pink = np.where(band, 1 / np.maximum(f, L_FREQ), 0.0)
    alpha = np.where(band, np.exp(-0.5 * ((f - 10.0) / 1.0) ** 2), 0.0)

    n_sources = 2 * N_PAIRS + N_BACKGROUND
    background = to_time(coloured(rng, n_sources, pink), n_times)
    own = coloured(rng, n_sources, alpha)
    # only the paired sources carry an alpha rhythm
    own[2 * N_PAIRS :] = 0
    common = coloured(rng, N_PAIRS, alpha)
    lag = rng.uniform(*LAG_RANGE, size=N_PAIRS) * rng.choice([-1, 1], size=N_PAIRS)
    noise = rng.standard_normal((len(names), n_times))
    noise = mne.filter.filter_data(noise, SFREQ, L_FREQ, H_FREQ, verbose=False)
    noise /= noise.std()

    events = np.column_stack([np.arange(N_EPOCHS) * width, np.zeros(N_EPOCHS, int), np.ones(N_EPOCHS, int)])
    out = []
    for scenario, (coupling, zero_lag, snr) in SCENARIOS.items():
        rhythm = own.copy()
        shift = np.zeros(N_PAIRS) if zero_lag else lag
        # constant phase shift: the lag at 10 Hz
        partner = common * np.exp(-1j * shift)[:, None]
        rhythm[:N_PAIRS] = np.sqrt(1 - coupling) * own[:N_PAIRS] + np.sqrt(coupling) * common
        rhythm[N_PAIRS : 2 * N_PAIRS] = np.sqrt(1 - coupling) * own[N_PAIRS : 2 * N_PAIRS] + np.sqrt(coupling) * partner
        sources = background.copy()
        sources[: 2 * N_PAIRS] += snr * to_time(rhythm[: 2 * N_PAIRS], n_times)
        x = gain @ sources
        x += noise * SENSOR_NOISE * x[: len(SCALP_CHANNELS)].std(axis=1).mean()
        x = x.reshape(len(names), N_EPOCHS, width).transpose(1, 0, 2) * 1e-6

        infinity = x[:, : len(SCALP_CHANNELS)]
        average = infinity.mean(axis=1, keepdims=True)
        ears = x[:, len(SCALP_CHANNELS) :].mean(axis=1) - average[:, 0]
        data = infinity - average
        for reference in ["infinity", "average", "ears", "rest", "csd"]:
            y = infinity if reference == "infinity" else rereference(data, reference, scalp, forward, ears)
            epochs = mne.EpochsArray(y, scalp, events=events)
            con = connectome(epochs, *BANDS["alpha"])
            metrics = connectome_metrics(con)
            out.append(
                {
                    "recording": seed - SEED,
                    "scenario": scenario,
                    "reference": reference,
                    "ihs": metrics["lh_rh"],
                    "intra": metrics["intra"],
                    "mean_conn": metrics["mean_conn"],
                    "alpha_adj_db": parameterise(*epoch_spectrum(epochs), epochs.ch_names, 5.0)["alpha_adj_db"],
                }
            )
    return out


if __name__ == "__main__":
    results = Parallel(n_jobs=multiprocessing.cpu_count(), backend="loky", verbose=1)(
        delayed(simulate)(SEED + i) for i in range(N_RECORDINGS)
    )
    df = pd.DataFrame([r for result in results for r in result])

    def summarise(x: pd.Series) -> pd.Series:
        se = x.std() / np.sqrt(len(x))
        return pd.Series({"mean": x.mean(), "sd": x.std(), "lower": x.mean() - 1.96 * se, "upper": x.mean() + 1.96 * se})

    long = df.melt(["recording", "scenario", "reference"], var_name="metric", value_name="value")
    summary = long.groupby(["metric", "scenario", "reference"], sort=False)["value"].apply(summarise).unstack().reset_index()
    summary["n_recordings"] = N_RECORDINGS
    summary.to_csv(os.path.join("results", "reference_simulation.csv"), index=False)
    print(summary[summary["metric"] == "ihs"].round(4).to_string(index=False))
