"""Summarise the two rows of results/events.csv without reprocessing the signals."""

from pathlib import Path

import pandas as pd


def main():
    results = Path(__file__).resolve().parent / "results"
    events = pd.read_csv(results / "events.csv")
    lines = ["Earthquake estimates", "Times are in seconds from the start of each recording.", ""]
    for event in events.itertuples(index=False):
        lines.extend([
            f"Event {event.record}",
            f"  P arrived at {event.tP_s:.2f} s and S at {event.tS_s:.2f} s "
            f"(lag {event.lag_s:.2f} s).",
            f"  Distance {event.R_km:.2f} +/- {event.R_uncertainty_km:.2f} km "
            f"for a 1 s uncertainty in S. Origin time {event.origin_s:.2f} s.",
            f"  Raw horizontal PGV {event.PGV_cm_s:.5f} cm/s. Magnitude {event.M:.2f}.",
            "",
        ])
    closer = events.loc[events["R_km"].idxmin(), "record"]
    stronger = events.loc[events["M"].idxmax(), "record"]
    lines.append(f"Event {closer} was closer to the station. Event {stronger} was stronger.")
    text = "\n".join(lines) + "\n"
    (results / "report.txt").write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
