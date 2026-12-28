"""Build the thesis validation figure from the completed frozen study."""
import argparse
import json
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter

ROOT = Path(__file__).resolve().parents[1]
CONFIGURATIONS = (
    ("mean-pooling", "word", "Mean pool\nWord"),
    ("mean-pooling", "subword-bpe", "Mean pool\nBPE"),
    ("transformer-encoder", "word", "Transf.\nWord"),
    ("transformer-encoder", "subword-bpe", "Transf.\nBPE"),
)
VERSIONS = ("real", "fake", "fake-replay-control", "fake-finetuned")


def read_scores(batch):
    manifest = json.loads((batch / "manifest.json").read_text(encoding="utf-8"))
    scores = {}
    for run_id, run in manifest["conditions"].items():
        if run["status"] != "completed":
            raise ValueError(f"Run {run_id} is not completed.")
        identity = run["identity"]
        settings = identity["settings"]
        key = (identity["dataset"], settings["architecture"], settings["tokenizer_instance"],
               identity["version"], identity["seed"])
        if key in scores:
            raise ValueError(f"More than one setting for {key}; select one before plotting.")
        metrics = json.loads((batch / "runs" / run_id / "metrics.json").read_text(encoding="utf-8"))
        scores[key] = 100 * metrics["macro_f1"]
    return manifest["matrix"]["datasets"], manifest["matrix"]["hyperparameters"]["seed"], scores


def plot(batch, output):
    datasets, seeds, scores = read_scores(batch)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "text.color": "#182A3A", "axes.labelcolor": "#182A3A",
                         "xtick.color": "#33475A", "ytick.color": "#33475A",
                         "svg.fonttype": "none", "pdf.fonttype": 42})
    ink, real, synthetic = "#182A3A", "#245486", "#B35E24"
    positive, negative = "#14786D", "#AE4841"
    fig, (top, bottom) = plt.subplots(2, 1, sharex=True, figsize=(9.4, 6.1))
    fig.subplots_adjust(left=.105, right=.973, bottom=.15, top=.875, hspace=.45)
    positions, labels = [], []
    offsets = [.14 + .18 * i / max(1, len(seeds) - 1) for i in range(len(seeds))]

    for group, dataset in enumerate(datasets):
        start = group * 4.65
        for ax in (top, bottom):
            ax.text(start + 1.5, 1.025, dataset, transform=ax.get_xaxis_transform(),
                    va="bottom", ha="center", weight="bold", color=ink)
            if group:
                ax.axvline(start - .825, color="#CDD8E2", linewidth=.8, zorder=0)
        for index, (architecture, tokenizer, label) in enumerate(CONFIGURATIONS):
            x = start + index
            positions.append(x)
            labels.append(label)
            values = {version: [scores[dataset, architecture, tokenizer, version, seed] for seed in seeds]
                      for version in VERSIONS}
            seed_x = [x + offset for offset in offsets]
            real_mean, fake_mean = mean(values["real"]), mean(values["fake"])
            top.plot([x, x], [fake_mean, real_mean], color="#B7C7D6", linewidth=1.3, zorder=2)
            for version, color, marker in (("real", real, "o"), ("fake", synthetic, "s")):
                top.scatter(seed_x, values[version], color=color, alpha=.42, marker=marker,
                            s=13, linewidths=0, zorder=3)
                top.scatter(x, mean(values[version]), color=color, marker=marker,
                            s=40, edgecolors="white", linewidths=.65, zorder=4)

            differences = [treatment - replay for treatment, replay in
                           zip(values["fake-finetuned"], values["fake-replay-control"])]
            delta = mean(differences)
            bottom.plot([x, x], [0, delta], color="#B7C7D6", linewidth=1.3, zorder=2)
            bottom.scatter(seed_x, differences, color=[positive if d >= 0 else negative for d in differences],
                           alpha=.45, marker="o", s=13, linewidths=0, zorder=3)
            bottom.scatter(x, delta, color=positive if delta >= 0 else negative, marker="D",
                           s=42, edgecolors="white", linewidths=.65, zorder=4)

    bottom.set_xlim(-.55, positions[-1] + .65)
    bottom.set_xticks(positions, labels)
    top.tick_params(axis="x", labelbottom=False)
    for ax in (top, bottom):
        ax.grid(axis="y", color="#E5ECF2", linewidth=.7)
        ax.set_axisbelow(True)
        ax.tick_params(axis="both", length=0, pad=5, labelsize=9)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#A9B9C9")
    bottom.tick_params(axis="x", labelsize=8)
    top.set(ylim=(20, 92), ylabel="Validation macro F1 (%)")
    top.yaxis.set_major_locator(FixedLocator([20, 30, 40, 50, 60, 70, 80, 90]))
    bottom.set(ylim=(-4.4, 11.9), ylabel="Change in macro F1 (pp)")
    bottom.yaxis.set_major_locator(FixedLocator([-4, -2, 0, 2, 4, 6, 8, 10]))
    bottom.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:+g}".replace("-", "−") if x else "0"))
    bottom.axhline(0, color="#586B7F", linewidth=1, zorder=1)
    top.set_title("A  Real vs. synthetic training", loc="left", fontsize=12, weight="bold", pad=28)
    bottom.set_title("B  Supplement vs. replay only", loc="left", fontsize=12, weight="bold", pad=28)

    def legend_marker(marker, color, label):
        return Line2D([], [], linestyle="none", marker=marker, color=color, markersize=6, label=label)

    for ax, handles in (
        (top, [legend_marker("o", real, "Real"), legend_marker("s", synthetic, "Definition-guided synthetic")]),
        (bottom, [legend_marker("D", negative, "Lower than replay"), legend_marker("D", positive, "Higher than replay")]),
    ):
        ax.legend(handles=handles, loc="lower right", bbox_to_anchor=(1, 1.135), ncol=2,
                  frameon=False, handletextpad=.35, columnspacing=.85, fontsize=9, borderaxespad=0)
    seed_labels = ", ".join(map(str, seeds))
    fig.text(.105, .042, f"Small marks: individual seeds ({seed_labels}). Large marks: seed means. Panel B uses paired differences.",
             fontsize=8.5, color="#44596D")
    output.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "svg", "png"):
        fig.savefig(output.with_suffix(f".{ext}"), dpi=300, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, default=ROOT / "Runs/batches/final-study")
    parser.add_argument("--output", type=Path, default=ROOT / "Experiments/docs/figures/validation_results",
                        help="Output path stem for the PDF, SVG, and PNG.")
    args = parser.parse_args()
    plot(args.batch, args.output)
