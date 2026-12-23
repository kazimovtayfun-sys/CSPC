"""Plots for the eight analysis steps, using the arrays returned by analyse()."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


INK, BLUE, TEAL, ORANGE = "#183247", "#225DA1", "#008378", "#C14C24"
GREY, GRID = "#566D80", "#DDE6EB"
COLORS = [BLUE, TEAL, ORANGE]
CHANNELS = ["Z   Vertical", "N   North–south", "E   East–west"]


def panels(title, height, rows=1, cols=1, **kwargs):
    fig, axs = plt.subplots(rows, cols, figsize=(10.6, height), layout="constrained",
                            **kwargs)
    fig.suptitle(title, x=0.016, ha="left", fontsize=16, weight="bold", color=INK)
    for ax in np.atleast_1d(axs).flat:
        ax.set_axisbelow(True)
        ax.grid(color=GRID, linewidth=0.65)
        ax.margins(x=0)
        ax.spines[["top", "right"]].set_visible(False)
    return fig, axs


def save(fig, out, name):
    fig.savefig(out / f"{name}.png", dpi=175, facecolor="white")
    plt.close(fig)


def plot_record(event, out):
    plt.rcParams.update({
        "font.size": 10, "text.color": INK, "axes.labelcolor": INK,
        "xtick.color": GREY, "ytick.color": GREY, "axes.edgecolor": "#B0C1CC",
        "axes.titlelocation": "left", "axes.titlesize": 11, "axes.titleweight": "bold",
        "legend.framealpha": 0.96, "legend.edgecolor": "none", "legend.fontsize": 9,
        "figure.constrained_layout.h_pad": 0.10, "figure.constrained_layout.w_pad": 0.12,
    })
    data = event["signals"]
    t, fs, raw, clean = (data[key] for key in ("t", "fs", "raw", "clean"))
    tp, ts, peak = (event[key] for key in ("tP_s", "tS_s", "horizontal_peak_s"))
    z_env, h_env = data["z_env"], data["h_env"]
    quiet = t < t[0] + 60
    a, b = data["band"]
    z = raw[0]
    end = t[-1] + 1 / fs

    fig, axs = panels("A   /   Three components of ground velocity", 6.3, 3, 2,
                      sharex="col", gridspec_kw={"width_ratios": [1.65, 1]})
    for i, (x, color, name) in enumerate(zip(raw, COLORS, CHANNELS)):
        left, right = axs[i]
        left.plot(t, x * 1000, color=color, lw=0.65)
        left.set(xlim=(0, end), ylabel="mm/s")
        left.set_title(name, color=color)
        right.plot(t[quiet], x[quiet] * 1000, color=color, lw=0.55)
        right.set(xlim=(0, 60), ylim=(-0.008, 0.008), yticks=[-0.005, 0, 0.005])
        right.set_title(f"{name[0]}   /   First 60 s in mm/s", color=color)
    for ax in axs[-1]:
        ax.set_xlabel("Time from start (s)")
    save(fig, out, "01_record")

    # Draw both halves of the FFT before restricting the log-log plot to f > 0.
    f = np.fft.fftfreq(len(z), d=1 / fs)
    spectrum = np.fft.fft(z)
    amplitude = 2 * np.abs(spectrum) / len(z) * 1000
    fig, _ = panels("A   /   Reading the vertical spectrum", 7.0, 2, 2)
    grid = fig.axes[0].get_gridspec()
    for ax in fig.axes[2:]:
        ax.remove()
    idx, hz = fig.axes
    idx.plot(amplitude, lw=0.7, color=BLUE)
    idx.margins(x=0.025)
    idx.set(title="FFT storage order", xlabel="Array index", ylabel="Amplitude (mm/s)")
    hz.plot(np.fft.fftshift(f), np.fft.fftshift(amplitude), lw=0.7, color=BLUE)
    hz.set(title="Frequency order", xlabel="Signed frequency (Hz)", xlim=(-fs/2, fs/2))
    hz.set_ylim(idx.get_ylim())
    ax = fig.add_subplot(grid[1, :])
    ax.set_axisbelow(True)
    ax.grid(color=GRID, lw=0.65)
    ax.spines[["top", "right"]].set_visible(False)
    ax.axvspan(a, b, fc="#E1F2EF", zorder=0, label=f"Pass band  {a:g}–{b:g} Hz")
    for x, color, label in [(z, BLUE, "Full record"), (z[quiet], ORANGE, "First 60 s")]:
        freq = np.fft.fftfreq(len(x), d=1 / fs)
        amp = 2 * np.abs(np.fft.fft(x)) / len(x) * 1000
        ax.loglog(freq[freq > 0], amp[freq > 0], lw=0.55, color=color, label=label)
    ax.set(xlabel="Positive frequency (Hz)", ylabel="Amplitude (mm/s)",
           xlim=(fs / len(z), fs / 2), title="Background and earthquake")
    ax.legend(loc="lower left", ncol=3)
    save(fig, out, "02_spectra")

    fig, axs = panels("A   /   What the band-pass filter removes", 5.9, 3, sharex=True)
    for ax, x, color, title in zip(
        axs, [z, clean[0], z - clean[0]], [INK, TEAL, ORANGE],
        ["Raw Z", f"Filtered Z   /   {a:g}–{b:g} Hz", "Removed signal   /   raw minus filtered"],
    ):
        ax.plot(t, x * 1000, lw=0.65, color=color)
        ax.set(xlim=(0, end), ylim=(-6.2, 6.2), ylabel="mm/s", title=title)
    axs[-1].set_xlabel("Time from start (s)")
    save(fig, out, "03_filter")

    fig, axs = panels("A   /   Smoothing and the first arrival", 5.7, 2)
    for ax, limits, label in zip(axs, [(0, end), (tp - 3, tp + 10)],
                                 ["Full vertical envelope", "Detail around the P onset"]):
        for signal, color, width, name in [
            (data["z_short"], "#829FBF", 0.85, "0.05 s"),
            (z_env, BLUE, 1.65, "0.5 s"),
            (data["z_long"], ORANGE, 1.9, "5 s"),
        ]:
            ax.plot(t, signal * 1000, color=color, lw=width, label=name)
        ax.set(xlim=limits, ylim=(0, None), ylabel="Z envelope (mm/s)", title=label)
    axs[0].legend(ncol=3, loc="upper right")
    axs[1].set_xlabel("Time from start (s)")
    save(fig, out, "04_envelopes")

    fig, axs = panels("A   /   Arrival times on the filtered channels", 8.1, 4,
                      sharex=True, gridspec_kw={"height_ratios": [1, 1, 1, 1.55]})
    for ax, x, name, color in zip(axs[:3], clean, CHANNELS, COLORS):
        ax.plot(t, 1000 * x, color=color, lw=0.7)
        ax.set(ylabel="mm/s", title=name, xlim=(tp - 15, ts + 42))
    for ax in axs:
        ax.axvline(tp, color=BLUE, ls="--", lw=1.45, label=f"P  {tp:.2f} s")
        ax.axvline(ts, color=ORANGE, ls="--", lw=1.45, label=f"S  {ts:.2f} s")
    axs[0].legend(loc="lower right", bbox_to_anchor=(1, 1.01), borderaxespad=0, ncol=2)
    ax = axs[-1]
    ax.set(title="Half-second envelopes", xlabel="Time from start (s)", ylabel="mm/s")
    for x, color, level, name, pick in zip([z_env, h_env], [BLUE, ORANGE], data["levels"],
                                           ["Z", "Horizontal"], [tp, ts]):
        ax.plot(t, x * 1000, color=color, lw=1.3, label=name)
        ax.axhline(level * 1000, color=color, ls=":", lw=1.1)
        ax.scatter(pick, level * 1000, color=color, zorder=4, s=30)
    ax.plot(peak, h_env.max() * 1000, "o", color=INK, ms=6, label=f"Peak  {peak:.2f} s")
    ax.set_ylim(-0.28, h_env.max() * 1120)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles[2:], labels[2:], loc="upper left")
    save(fig, out, "05_arrivals")

    fig, ax = panels("A   /   Distance depends on which time is picked", 4.2)
    factor = event["R_km"] / event["lag_s"]
    lag = np.linspace(0, peak - tp + 5, 200)
    ax.plot(lag, lag * factor, color=GREY, lw=1.45)
    for time, color, label, offset in [(ts, TEAL, "S onset", (-8, 14)),
                                       (peak, ORANGE, "Envelope maximum", (-5, 14))]:
        x = time - tp
        y = x * factor
        ax.plot([x, x], [0, y], color=color, ls=":", lw=1.2)
        ax.scatter(x, y, color=color, s=65, zorder=3)
        ax.annotate(f"{label}   {x:.2f} s  /  {y:.1f} km", (x, y), xytext=offset,
                    textcoords="offset points", ha="right", color=color, weight="bold")
    ax.set(xlabel="Time since the P arrival (s)", ylabel="Inferred distance (km)",
           ylim=(0, lag[-1] * factor * 1.10), xlim=(0, lag[-1]))
    save(fig, out, "06_distance")

    fig, axs = panels("A   /   When different frequencies arrive", 6.4, 2,
                      sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})
    freq, times, power = data["spectrogram"]
    db = 10 * np.log10(np.maximum(power, np.finfo(float).tiny))
    mesh = axs[0].pcolormesh(times, freq, db, shading="auto", cmap="magma",
                             vmin=-135, vmax=-60)
    axs[0].set(ylim=(0, 10), ylabel="Frequency (Hz)", title="Raw Z   /   256-sample windows")
    fig.colorbar(mesh, ax=axs, label="Power density (dB re 1 (m/s)²/Hz)", shrink=0.87)
    for moment, label in [(tp, "P"), (ts, "S")]:
        axs[0].axvline(moment, color="white", lw=1.15, ls="--")
        axs[0].text(moment - 2, 9.5, label, color="white", ha="right", va="top", weight="bold",
                    bbox=dict(fc=INK, ec="none", pad=1.6))
    slow = np.fft.ifft(spectrum * (np.abs(f) < a)).real
    axs[1].plot(t, slow * 1000, color=TEAL, lw=1.1)
    i = np.argmax(slow)
    axs[1].annotate("Slow wave packet", (t[i], slow[i] * 1000), xytext=(38, -12),
                    textcoords="offset points", color=INK, weight="bold",
                    arrowprops=dict(arrowstyle="->", color=INK))
    axs[1].set(xlabel="Time from start (s)", ylabel="mm/s", xlim=(0, end),
               title=f"Long-period motion   /   Z below {a:g} Hz")
    save(fig, out, "07_spectrogram")

    fig, ax = panels("A   /   Peak ground velocity for the magnitude estimate", 4.0)
    speed = np.hypot(raw[1], raw[2]) * 100
    i = np.argmax(speed)
    ax.plot(t, speed, color=TEAL, lw=0.7)
    ax.scatter(t[i], speed[i], color=ORANGE, zorder=3, s=45)
    ax.annotate(f"{speed[i]:.3f} cm/s at {t[i]:.2f} s", (t[i], speed[i]), xytext=(18, 2),
                textcoords="offset points", va="center", color=ORANGE, weight="bold")
    ax.set(xlabel="Time from start (s)", ylabel="Raw horizontal speed (cm/s)",
           xlim=(0, end), ylim=(0, 1.12 * speed[i]))
    save(fig, out, "08_magnitude")
