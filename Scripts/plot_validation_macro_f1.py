"""Render the seed-averaged validation macro F1 grid from results.csv."""
import argparse
import csv
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize, to_rgb
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("CLINC150", "AG-News", "SST-2")
MODELS = (("mean-pooling", "Mean pooling"), ("transformer-encoder", "Transformer"))
TOKENIZERS = (("word", "Word"), ("subword-bpe", "BPE"))
CONDITIONS = (("real", "Real"), ("fake", "Synthetic"),
              ("fake-replay-control", "Replay only"), ("fake-finetuned", "Replay +\nsupplement"))
SEEDS = (42, 43, 44)


def read_scores(path):
    with path.open(newline="", encoding="utf-8-sig") as source:
        scores = {}
        for row in csv.DictReader(source):
            key = (row["dataset"], row["architecture"], row["tokenizer_instance"],
                   row["version"], int(row["seed"]))
            score = float(row["macro_f1"])
            if key in scores or not 0 <= score <= 1:
                raise ValueError(f"Duplicate configuration or invalid macro F1: {key}")
            scores[key] = 100 * score
    expected = {(dataset, model, tokenizer, condition, seed)
                for dataset in DATASETS for model, _ in MODELS for tokenizer, _ in TOKENIZERS
                for condition, _ in CONDITIONS for seed in SEEDS}
    if scores.keys() != expected:
        raise ValueError(f"Unexpected grid: {len(expected - scores.keys())} missing and "
                         f"{len(scores.keys() - expected)} extra runs")
    return scores


def plot(scores, output):
    ink = "#172A3C"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "text.color": ink, "pdf.fonttype": 42, "svg.fonttype": "none"})
    fig = plt.figure(figsize=(7.1, 4.65), facecolor="white")
    ax = fig.add_axes((.035, .19, .93, .64))
    edges = [0, 4.32, 8.64]
    ax.set(xlim=(-2.33, 4), ylim=(edges[-1] + 3.5, -.5))
    ax.set_axis_off()
    cmap = LinearSegmentedColormap.from_list("validation_blue", ["#EDF5FC", "#77ADD6", "#164675"])
    norm = Normalize(25, 90)
    fig.text(.035, .934, "Validation macro F1 by configuration", size=15, weight="bold")
    fig.text(.035, .89, "Mean of three training seeds (42–44); evaluated on real validation data.",
             size=9.5, color="#43576A")

    for col, (_, title) in enumerate(CONDITIONS):
        ax.text(col + .5, -.57, title, ha="center", va="bottom", weight="bold",
                size=9.2, linespacing=1.05)

    for dataset, first in zip(DATASETS, edges):
        ax.add_patch(Rectangle((-2.33, first - .47), 2.25, 3.94, facecolor="#F3F6F9", lw=0))
        ax.text(-2.20, first + 1.5, dataset, va="center", size=9.6, weight="bold")
        ax.plot([-1.49, -1.49], [first - .26, first + 3.26], color="#D6E0E9", lw=.7)
        for mi, (model, model_label) in enumerate(MODELS):
            for ti, (tokenizer, tokenizer_label) in enumerate(TOKENIZERS):
                y = first + 2 * mi + ti
                ax.text(-1.37, y, f"{model_label} / {tokenizer_label}", va="center", size=8.6)
                for x, (condition, _) in enumerate(CONDITIONS):
                    value = mean(scores[dataset, model, tokenizer, condition, seed] for seed in SEEDS)
                    color = cmap(norm(value))
                    ax.add_patch(Rectangle((x + .02, y - .47), .96, .94, facecolor=color, lw=0))
                    linear = [c / 12.92 if c <= .04045 else ((c + .055) / 1.055) ** 2.4
                              for c in to_rgb(color)]
                    luminance = sum(c * w for c, w in zip(linear, (.2126, .7152, .0722)))
                    ax.text(x + .5, y, f"{value:.2f}", ha="center", va="center",
                            color="white" if luminance < .20 else "#102031", size=10)

    bar_ax = fig.add_axes((.38, .105, .31, .024))
    bar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=bar_ax,
                       orientation="horizontal", ticks=(30, 45, 60, 75, 90))
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=2.5, pad=2, labelsize=8, colors="#43576A")
    fig.text(.71, .117, "Macro F1 (%)", va="center", size=9, color="#43576A")

    output.parent.mkdir(parents=True, exist_ok=True)
    for suffix in (".pdf", ".svg", ".png"):
        fig.savefig(output.with_suffix(suffix), dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "results.csv")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "Experiments/docs/figures/validation_macro_f1_heatmap")
    args = parser.parse_args()
    plot(read_scores(args.input), args.output)
