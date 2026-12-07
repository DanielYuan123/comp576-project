"""Build paired summaries and follow-up figures from recorded runs."""
import argparse
import json
import math
import statistics as stats
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from figures import cam_figure, open_text, read_csv, save, write_csv, LABELS, MODELS


def scores(folder):
    output = {}
    for row in read_csv(folder / "metrics.csv"):
        key = tuple(row[col] for col in ("architecture", "policy", "budget", "seed"))
        output.setdefault(key, {})[row["condition"]] = float(row["macro_f1"])
    for key, values in output.items():
        yield key, (100 * values["clean"], 100 * stats.mean(
            value for name, value in values.items() if name != "clean"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--original", type=Path, default=Path("results"))
    parser.add_argument("--followup", type=Path, default=Path("followup"))
    args = parser.parse_args()
    root = args.followup
    shadow = dict(scores(args.original))
    paired = []
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.3), layout="constrained", sharex=True)
    for idx, (folder, model, extra) in enumerate((
            ("long-mobile", "mobilenet", "cutmix"), ("long-resnet", "resnet18", "mixup"))):
        data = dict(scores(root / folder))
        history = read_csv(root / folder / "learning_curves.csv")
        for policy, color in (("geometry", "#516983"), (extra, "#106f62")):
            for ax, metric, ylabel in zip(axes[idx], ("training_loss", "validation_f1"),
                                          ("Training loss", "Validation macro-F1")):
                by_epoch = {}
                for row in history:
                    if row["policy"] == policy:
                        by_epoch.setdefault(int(row["epoch"]), []).append(float(row[metric]))
                means = [stats.mean(vals) for vals in by_epoch.values()]
                sd = [stats.stdev(vals) for vals in by_epoch.values()]
                x = list(by_epoch)
                ax.plot(x, means, color=color, label=LABELS[policy])
                ax.fill_between(x, np.subtract(means, sd), np.add(means, sd), color=color, alpha=.16)
                ax.axvline(8, color="#979797", linewidth=.75)
                ax.set_title(f"{MODELS[model]} · {ylabel}")
        for seed in ("11", "22", "33"):
            for run, values in (("8 epochs", shadow), ("30 epochs", data)):
                left = values[(model, "geometry", "20", seed)]
                right = values[(model, extra, "20", seed)]
                paired.append(dict(protocol=run, architecture=model, comparison=f"{extra} vs geometry",
                                   budget=20, seed=seed, clean_control=left[0],
                                   clean_treatment=right[0], corrupted_control=left[1],
                                   corrupted_treatment=right[1], corrupted_difference=right[1]-left[1]))
        axes[idx][0].legend(frameon=False)
    for ax in axes[-1]:
        ax.set_xlabel("Epoch")
    save(fig, root, "learning_curves")
    fixed = dict(scores(root / "fixed-steps"))
    for seed in ("11", "22", "33"):
        for policy in ("geometry", "mixup"):
            for protocol, values in (("8 epochs", shadow), ("216 planned steps", fixed)):
                low = values[("resnet18", policy, "20", seed)]
                high = values[("resnet18", policy, "100", seed)]
                paired.append(dict(protocol=protocol, architecture="resnet18",
                                   comparison=f"100% vs 20% · {policy}", budget="20/100", seed=seed,
                                   clean_control=low[0], clean_treatment=high[0],
                                   corrupted_control=low[1], corrupted_treatment=high[1],
                                   corrupted_difference=high[1]-low[1]))
    assert all(math.isfinite(row["corrupted_difference"]) for row in paired)
    write_csv(root / "paired_comparisons.csv", paired)
    split_rows = []
    for split in (576, 577, 578):
        for suffix, model, policy in (("mobile", "mobilenet", "cutmix"),
                                      ("resnet", "resnet18", "mixup")):
            values = shadow if split == 576 else dict(scores(root / f"split-{split}-{suffix}"))
            for seed in ("11", "22", "33"):
                control = values[(model, "geometry", "20", seed)]
                treatment = values[(model, policy, "20", seed)]
                split_rows.append(dict(split_seed=split, model=model, policy=policy, seed=seed,
                                       corrupted_geometry=control[1], corrupted_treatment=treatment[1],
                                       corrupted_difference=treatment[1] - control[1]))
    write_csv(root / "split_sensitivity.csv", split_rows)
    with open_text(root / "cam-reference" / "gradcam.json") as stream:
        cam_figure(json.load(stream), root, same_target=True)


if __name__ == "__main__":
    main()
