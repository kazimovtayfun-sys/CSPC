"""Estimate earthquake distance and magnitude from a three-component seismogram."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import find_peaks, spectrogram


ROOT = Path(__file__).resolve().parent
LOW_HZ, HIGH_HZ = 0.5, 10.0
VP, VS = 6.2, 3.6  # km/s
KM_PER_SECOND = 1 / (1 / VS - 1 / VP)


def bandpass(x, fs, a, b):
    """Keep both signs of every FFT frequency between a and b Hz, inclusive."""
    if not 0 < a < b <= fs / 2:
        raise ValueError("Check the cut-offs against the Nyquist frequency.")
    f = np.fft.fftfreq(len(x), d=1 / fs)
    spectrum = np.fft.fft(x)
    spectrum[(np.abs(f) < a) | (np.abs(f) > b)] = 0
    return np.fft.ifft(spectrum).real


def envelope(x, fs, seconds=0.5):
    """Centred moving average of absolute velocity, in the input units."""
    w = round(seconds * fs)
    if not 1 <= w <= len(x):
        raise ValueError("The averaging window must fit the recording.")
    return np.convolve(np.abs(x), np.ones(w) / w, mode="same")


def first_crossing(t, mask, phase):
    # argmax would silently return zero if no sample crossed the threshold.
    indices = np.flatnonzero(mask)
    if not len(indices):
        raise ValueError(f"No {phase} arrival found.")
    return t[indices[0]]


def analyse(csv_file):
    """Return scalar event measurements and the arrays used to check the picks."""
    frame = pd.read_csv(csv_file)
    values = frame[["time_s", "Z", "N", "E"]].to_numpy(dtype=float)
    if len(values) < 256 or not np.isfinite(values).all():
        raise ValueError("Expected at least 256 complete, finite samples.")
    t, z, n, e = values.T
    dt = t[1] - t[0]
    if dt <= 0 or not np.allclose(np.diff(t), dt, rtol=1e-6, atol=1e-10):
        raise ValueError("Samples must be evenly spaced in increasing time.")
    fs = 1 / dt
    if not np.allclose(np.fft.ifft(np.fft.fft(z)).real, z):
        raise ArithmeticError("The unfiltered FFT round trip failed.")

    raw = np.array([z, n, e])
    clean = np.array([bandpass(x, fs, LOW_HZ, HIGH_HZ) for x in raw])
    z_env = envelope(clean[0], fs)
    h_env = envelope(np.hypot(clean[1], clean[2]), fs)
    p_level = 0.05 * z_env.max()
    s_level = 0.10 * h_env.max()
    tp = first_crossing(t, z_env > p_level, "P")
    ts = first_crossing(t, (t > tp + 2) & (h_env > s_level), "S")

    peaks, _ = find_peaks(h_env)
    if not len(peaks):
        raise ValueError("The horizontal envelope has no interior peak.")
    peak = peaks[np.argmax(h_env[peaks])]
    distance = (ts - tp) * KM_PER_SECOND
    origin = tp - distance / VP
    # Use the two simultaneous raw components, before filtering or smoothing.
    pgv = 100 * np.hypot(n, e).max()  # m/s to cm/s
    magnitude = (np.log10(pgv) + np.log10(distance) + 1.0) / 0.55
    frequencies, windows, power = spectrogram(z, fs=fs, nperseg=256)

    return {
        "record": Path(csv_file).stem.removeprefix("seismogram_"),
        "tP_s": tp,
        "tS_s": ts,
        "lag_s": ts - tp,
        "R_km": distance,
        "R_uncertainty_km": KM_PER_SECOND * 1.0,  # S pick uncertainty of 1 s
        "origin_s": origin,
        "PGV_cm_s": pgv,
        "M": magnitude,
        "horizontal_peak_s": t[peak],
        "signals": {
            "t": t, "fs": fs, "raw": raw, "clean": clean,
            "z_env": z_env, "h_env": h_env, "levels": (p_level, s_level),
            "z_short": envelope(clean[0], fs, 0.05),
            "z_long": envelope(clean[0], fs, 5.0),
            "band": (LOW_HZ, HIGH_HZ),
            "spectrogram": (frequencies, windows + t[0], power),
        },
    }


def main():
    from figures import plot_record

    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    events = [analyse(ROOT / "data" / f"seismogram_{name}.csv") for name in "AB"]
    # The exploratory figures are for record A. Both estimates use the same code.
    plot_record(events[0], out)
    rows = [{k: v for k, v in event.items() if k != "signals"} for event in events]
    table = pd.DataFrame(rows)
    table.to_csv(out / "events.csv", index=False, float_format="%.8f")
    print(table.round(5).to_string(index=False))


if __name__ == "__main__":
    main()
