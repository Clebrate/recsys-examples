"""Plot the audited, complete real transport campaign as standalone PNG and SVG.

Usage:
    python3 transport_study/plot.py
    python3 transport_study/plot.py --input transport_study/run1 --output-dir transport_study/figures

No plot is written until analyze.audit confirms all 240 versioned measurements.
Matplotlib is an optional plotting dependency; this script never installs it.
"""
import argparse
from pathlib import Path

import analyze


HERE = Path(__file__).resolve().parent
LABELS = {
    "tcp1": "TCP, 1 stream",
    "tcp4": "TCP, 4 streams",
    "rdma_host": "RDMA -> host -> GPU",
    "rdma_gpu": "RDMA -> GPU",
    "recompute": "Recompute (timing reference)",
    "local_gpu": "KV in GPU (compute reference)",
}
COLORS = {"tcp1": "#E69F00", "tcp4": "#0072B2",
          "rdma_host": "#CC79A7", "rdma_gpu": "#009E73",
          "recompute": "#4D4D4D", "local_gpu": "#969696"}
MARKERS = {"tcp1": "o", "tcp4": "s", "rdma_host": "^", "rdma_gpu": "D",
           "recompute": "x", "local_gpu": "+"}


def make_figure(groups):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as error:
        raise RuntimeError("Plotting requires matplotlib; no dependency was installed. "
                           "Run in an environment that already provides matplotlib.") from error

    lengths = [512, 4096, 16384, 32768]
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), sharex=True, sharey="row")
    fig.subplots_adjust(left=.085, right=.985, top=.87, bottom=.19, hspace=.30, wspace=.13)
    for row, batch in enumerate((1, 8)):
        for col, policy in enumerate(("whole", "layer")):
            axis = axes[row, col]
            for mode in (*analyze.MODES, "recompute", "local_gpu"):
                reference = mode in analyze.REFERENCES
                mode_policy = "reference" if reference else policy
                statistics = [analyze.metrics(groups[batch, length, mode, mode_policy], "mean_ms")
                              for length in lengths]
                middle, low, high = (list(values) for values in zip(*statistics))
                color = COLORS[mode]
                axis.fill_between(lengths, low, high, color=color,
                                  alpha=.08 if reference else .14, linewidth=0)
                axis.plot(lengths, middle, color=color, marker=MARKERS[mode],
                          linestyle="--" if reference else "-",
                          linewidth=1.5 if reference else 2,
                          markersize=5.5, label=LABELS[mode])
            axis.set_yscale("log")
            axis.set_xticks(lengths, ["512", "4K", "16K", "32K"])
            axis.tick_params(axis="x", labelbottom=True)
            axis.set_xlabel("History length (tokens)")
            if col == 0:
                axis.set_ylabel("End-to-end latency (ms, log scale)")
            policy_label = "Full prefetch before compute" if policy == "whole" else "Layer transfer/compute pipeline"
            axis.set_title(f"B = {batch}  |  {policy_label}", fontsize=11)
            axis.grid(True, which="major", color="#D9D9D9", linewidth=.65)
            axis.grid(True, which="minor", axis="y", color="#EEEEEE", linewidth=.4)
            axis.set_axisbelow(True)
            axis.margins(x=.04)
    fig.suptitle("Measured synthetic HSTU M / BF16 | 3 rounds", fontsize=16, y=.975)
    fig.text(.5, .926, "Median of three per-round mean latencies; shaded range is their minimum to maximum",
             ha="center", fontsize=10, color="#444444")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.5, .077),
               ncol=3, frameon=False, fontsize=10, columnspacing=2.3)
    same_pair = len({tuple(record["nodes"]) for group in groups.values() for record in group}) == 1
    provenance_note = "This campaign used the same H100 node pair for all paths and all three rounds." if same_pair else "All paths for each shape/repeat share an H100 node pair; rounds span node pairs."
    fig.text(.5, .045, "Synthetic always-hit KV. " + provenance_note,
             ha="center", fontsize=8.5, color="#555555")
    fig.text(.5, .023, "References show compute timing only; recompute uses different synthetic inputs. Range is not a confidence interval.",
             ha="center", fontsize=8.5, color="#555555")
    return fig, plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=HERE / "run1",
                        help="Directory containing the complete real transport.jsonl")
    parser.add_argument("--output-dir", type=Path, default=HERE / "figures",
                        help="Destination for transport_latency.png and transport_latency.svg")
    args = parser.parse_args()
    source = args.input / "transport.jsonl"
    try:
        records, groups = analyze.audit(source)
        figure, pyplot = make_figure(groups)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(2, f"Cannot create measurement plots: {error}\n")
    # Keep output creation after the complete-dataset audit and dependency check.
    args.output_dir.mkdir(parents=True, exist_ok=True)
    try:
        for suffix in ("png", "svg"):
            path = args.output_dir / f"transport_latency.{suffix}"
            figure.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
            print(f"WROTE {path}")
    finally:
        pyplot.close(figure)
    print(f"AUDITED {len(records)} real measurement records; version {analyze.BENCHMARK_VERSION}")


if __name__ == "__main__":
    main()
