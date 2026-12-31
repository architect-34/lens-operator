"""Combine the two timing runs. Rules: docs/metrics.md.

Reads results/speed_run1.json and speed_run2.json; writes
results/speed_comparison.json and results/speed.png (batches of 32).
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS = Path(__file__).resolve().parents[1] / "results"
PLOT_BATCH, INK, MUTED = "32", "#0b0b0b", "#52514e"
SHOWN = {"exact, plain, 16 rays": "16 rays, untuned", "exact, tuned, 16 rays": "16 rays", "exact, tuned, 4 rays": "4 rays", "exact, tuned, 1 ray": "1 ray per pixel",
         "unet, 16-bit": "16-bit", "unet, full 32-bit": "32-bit", "fno, 16-bit": "16-bit", "fno, full 32-bit": "32-bit"}
COLOURS = {"exact": ("#52514e", "Exact ray tracer", "s"), "unet": ("#2a78d6", "U-Net", "o"), "fno": ("#eb6834", "FNO", "^")}


def main() -> None:
    runs = [json.loads((RESULTS / f"speed_run{r}.json").read_text())["methods"] for r in (1, 2)]
    names, batches = list(runs[0]), list(sorted(runs[0]["unet, 16-bit"]["batches"], key=int))
    time = {n: {b: [r[n]["batches"][b]["ms_per_image"] for r in runs] for b in batches} for n in names}

    def faster(a, b, size):
        return all(x <= 0.9 * y for x, y in zip(time[a][size], time[b][size]))

    report = {"ms_per_image": {n: {b: sum(t) / 2 for b, t in row.items()} for n, row in time.items()},
              "error_mean": {n: runs[0][n]["error_mean"] for n in names},
              "largest_change_between_runs": max(abs(t[0] - t[1]) / min(t) for row in time.values() for t in row.values()), "networks_against_exact": {}}
    for net in (n for n in names if not n.startswith("exact")):
        for exact in (n for n in names if n.startswith("exact")):
            report["networks_against_exact"][f"{net} / {exact}"] = {
                b: {"time_ratio": report["ms_per_image"][net][b] / report["ms_per_image"][exact][b],
                    "faster": "network" if faster(net, exact, b) else "exact" if faster(exact, net, b) else "tie"} for b in batches}
    (RESULTS / "speed_comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    print("largest change between runs", report["largest_change_between_runs"])
    for k, v in report["networks_against_exact"].items():
        print(f"{k:50s}", {b: (round(x["time_ratio"], 2), x["faster"]) for b, x in v.items()})

    fig, ax = plt.subplots(figsize=(7.6, 4.4), dpi=160)
    for key, (colour, label, marker) in COLOURS.items():
        for i, n in enumerate(n for n in SHOWN if n.startswith(key)):
            x, y = report["ms_per_image"][n][PLOT_BATCH], 100 * report["error_mean"][n]
            ax.scatter(x, y, s=64, color=colour, marker=marker, zorder=3, edgecolor="white", linewidth=1, label=label if i == 0 else None)
            left = n == "exact, tuned, 16 rays"
            ax.annotate(SHOWN[n], (x, y), xytext=(-7, 5) if left else (7, 5), textcoords="offset points", ha="right" if left else "left", fontsize=9, color=MUTED)
    ax.set_xscale("log")
    ax.set_xlim(0.012, 8)
    ax.set_ylim(-1, 27)
    ax.set_xticks([0.02, 0.1, 0.5, 1, 5], ["0.02", "0.1", "0.5", "1", "5"])
    ax.minorticks_off()
    ax.set_xlabel("Time per image (ms, batches of 32)", color=INK)
    ax.set_ylabel("Mean image error (%)", color=INK)
    ax.set_title("The exact ray tracer is both faster and more accurate", loc="left", fontsize=11, color=INK)
    ax.grid(color="#e8e7e3", linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(RESULTS / "speed.png")


if __name__ == "__main__":
    main()
