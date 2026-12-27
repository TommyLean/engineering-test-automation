"""Acceptance check for a 0–10 bar, 4–20 mA pressure transmitter."""

import argparse
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

COLUMNS = ["time_s", "reference_bar", "current_ma"]


def read_log(source):
    with warnings.catch_warnings():
        warnings.simplefilter("error", pd.errors.ParserWarning)
        data = pd.read_csv(source, skip_blank_lines=False, index_col=False)
    if list(data) != COLUMNS or data.empty:
        raise ValueError(f"Expected non-empty CSV with {COLUMNS}")
    data = data.apply(pd.to_numeric, errors="raise").astype(float)
    if not np.isfinite(data).all().all():
        raise ValueError("Missing or non-finite value")
    if data.time_s.iloc[0] < 0 or (data.time_s.diff() <= 0).any():
        raise ValueError("Timestamps must be non-negative and strictly increasing")
    if not data.reference_bar.between(0, 10).all():
        raise ValueError("Reference pressure outside 0–10 bar")
    return data


def evaluate(data, tolerance=0.05):
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Invalid tolerance")
    rows = data.copy()
    rows["measured_bar"] = (rows.current_ma - 4) * 10 / 16
    rows["error_bar"] = rows.measured_bar - rows.reference_bar
    rows["tolerance_bar"] = tolerance
    rows["status"] = np.select(
        [~rows.current_ma.between(3.6, 21), rows.error_bar.abs() > tolerance + 1e-12],
        ["SIGNAL", "FAIL"],
        default="PASS",
    )
    return rows


def save_report(rows, out):
    out.mkdir(exist_ok=True, parents=True)
    rows.to_csv(out / "protocol.csv", index=False, float_format="%.12g")
    valid = rows.status != "SIGNAL"
    limit = rows.tolerance_bar.iloc[0]
    fig, ax = plt.subplots(figsize=(8, 3.3), layout="constrained")
    ax.axhspan(-limit, limit, color="#dcf3ed", label="Допуск")
    ax.axhline(0, color="#6b7280", lw=0.8)
    ax.plot(
        rows.time_s,
        rows.error_bar.where(valid),
        color="#17577a",
        marker="o",
        label="Погрешность",
    )
    bad = rows[rows.status == "FAIL"]
    ax.scatter(
        bad.time_s, bad.error_bar, s=70, color="#d74931", zorder=4, label="За допуском"
    )
    if not valid.all():
        ax.scatter(
            rows.time_s[~valid],
            np.zeros((~valid).sum()),
            marker="x",
            color="black",
            label="Сбой сигнала",
        )
    ax.set(xlabel="Время, с", ylabel="Измерено − задано, бар")
    ax.legend(ncol=2, fontsize=8)
    fig.savefig(out / "deviation.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("csv", type=Path)
    parser.add_argument("--tolerance", type=float, default=0.05)
    parser.add_argument("--out", type=Path, default=Path("out"))
    args = parser.parse_args()
    try:
        rows = evaluate(read_log(args.csv), args.tolerance)
        save_report(rows, args.out)
    except (OSError, ValueError, pd.errors.ParserWarning) as exc:
        parser.error(str(exc))
    print(rows.status.value_counts().to_string())
    return int(rows.status.ne("PASS").any())


if __name__ == "__main__":
    raise SystemExit(main())
