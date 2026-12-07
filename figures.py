"""Build poster figures and aggregated metrics from a completed experiment."""
import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageFilter

from experiment import CLASSES, POLICIES, SHIFTS, corruption, load_data, partition, write_csv

LABELS = dict(none="No augmentation", geometry="Geometry", photo="Photometric",
              mixup="MixUp", cutmix="CutMix")
MODELS = dict(resnet18="ResNet-18", mobilenet="MobileNetV3-Small", lbp="LBP + ridge")
COLORS = ["#24537A", "#677685", "#B14D2C", "#147D72", "#8C5383"]


def open_text(path):
    if path.exists():
        return path.open(newline="", encoding="utf-8")
    return gzip.open(path.with_suffix(path.suffix + ".gz"), "rt", newline="", encoding="utf-8")


def read_csv(path):
    with open_text(path) as stream:
        return list(csv.DictReader(stream))


def save(fig, directory, name):
    for extension in ("png", "svg"):
        fig.savefig(directory / f"{name}.{extension}", dpi=240, bbox_inches="tight", pad_inches=.22)
    plt.close(fig)


def summarize(rows):
    runs = defaultdict(dict)
    for row in rows:
        ident = row["architecture"], row["policy"], int(row["budget"]), int(row["seed"])
        runs[ident][row["condition"]] = row
    groups = defaultdict(list)
    for (model, policy, budget, _seed), conditions in runs.items():
        if set(conditions) != set(SHIFTS):
            raise ValueError("Incomplete condition set")
        clean = float(conditions["clean"]["macro_f1"])
        corruption = np.mean([float(row["macro_f1"]) for key, row in conditions.items() if key != "clean"])
        groups[model, policy, budget].append((clean, corruption, clean-corruption,
                                               float(conditions["clean"]["training_seconds"])))
    return [
        dict(architecture=model, policy=policy, budget=budget, seeds=len(scores),
             clean_f1=np.mean(scores, 0)[0], corrupted_f1=np.mean(scores, 0)[1],
             f1_drop=np.mean(scores, 0)[2], training_seconds=np.mean(scores, 0)[3],
             clean_sd=np.std(scores, 0, ddof=1)[0] if len(scores) > 1 else 0,
             corrupted_sd=np.std(scores, 0, ddof=1)[1] if len(scores) > 1 else 0)
        for (model, policy, budget), scores in sorted(groups.items())
    ]


def budget_figure(summary, directory):
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.3), sharex=True, sharey=True, layout="constrained")
    for column, model in enumerate(("resnet18", "mobilenet")):
        for row, metric in enumerate(("clean", "corrupted")):
            ax = axes[row, column]
            for policy, color in zip(POLICIES, COLORS):
                records = [item for item in summary if item["architecture"] == model and item["policy"] == policy]
                if records:
                    ax.errorbar([r["budget"] for r in records],
                                [100*r[f"{metric}_f1"] for r in records],
                                yerr=[100*r[f"{metric}_sd"] for r in records],
                                color=color, marker="o", capsize=3, label=LABELS[policy])
            lbp = [item for item in summary if item["architecture"] == "lbp"]
            if lbp:
                ax.plot([r["budget"] for r in lbp], [100*r[f"{metric}_f1"] for r in lbp],
                        "--", color="#272727", label=MODELS["lbp"])
            ax.set_title(f"{MODELS[model]} · {metric.capitalize()}")
            ax.set_xticks((20, 50, 100))
            ax.grid(axis="y", alpha=.2)
        axes[1, column].set_xlabel("Labeled training pool used (%)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Macro-F1 (%)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=3, loc="outside upper center", frameon=False)
    save(fig, directory, "01_label_budget")


def shift_figure(rows, directory):
    keys = tuple(SHIFTS)
    fig, axes = plt.subplots(2, 1, figsize=(10, 6.3), sharex=True, sharey=True, layout="constrained")
    for ax, model in zip(axes, ("resnet18", "mobilenet")):
        for policy, color in zip(POLICIES, COLORS):
            group = [[float(row["macro_f1"]) for row in rows
                      if row["architecture"] == model and row["policy"] == policy
                      and row["budget"] == "20" and row["condition"] == key] for key in keys]
            if all(group):
                ax.plot(np.arange(len(keys)), [100*np.mean(values) for values in group],
                        marker="o", label=LABELS[policy], color=color)
        ax.set_title(f"{MODELS[model]} · 20% labels")
        ax.set_ylabel("Macro-F1 (%)")
        ax.grid(axis="y", alpha=.2)
    axes[-1].set_xticks(np.arange(len(keys)), [k.replace("_", "\n").capitalize() for k in keys])
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=5, loc="outside upper center", frameon=False)
    save(fig, directory, "02_corruption_profile")


def confusion_figure(predictions, directory, seed):
    slots = ("clean", "noise_severe")
    selected = [r for r in predictions if r["architecture"] == "resnet18" and r["policy"] == "none"
                and r["budget"] == "20" and r["seed"] == str(seed)]
    if not selected:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), layout="constrained")
    classes = [label.replace("_", " ") for label in CLASSES]
    for ax, condition in zip(axes, slots):
        matrix = np.zeros((len(CLASSES), len(CLASSES)), dtype=int)
        for record in selected:
            if record["condition"] == condition:
                matrix[CLASSES.index(record["actual"]), CLASSES.index(record["predicted"])] += 1
        rates = matrix / np.maximum(matrix.sum(1, keepdims=True), 1)
        ax.imshow(rates, cmap="Blues", vmin=0, vmax=1)
        for (i, j), count in np.ndenumerate(matrix):
            ax.text(j, i, count, ha="center", va="center", color="white" if rates[i, j] > .5 else "#182331")
        ax.set_xticks(range(6), classes, rotation=40, ha="right")
        ax.set_yticks(range(6), classes)
        if ax is axes[0]:
            ax.set_ylabel("True class")
        ax.set_xlabel("Predicted class")
        ax.set_title("Clean" if condition == "clean" else "Severe Gaussian noise")
    fig.suptitle(f"ResNet-18 · no augmentation · 20% labels · seed {seed}")
    save(fig, directory, "03_confusion_counts")


def cam_figure(cams, directory, same_target=False):
    chosen = [row for row in cams if row["policy"] == "none"][:3]
    if not chosen:
        return
    fig, axes = plt.subplots(len(chosen), 4, figsize=(9, 2.45*len(chosen)),
                             squeeze=False, layout="constrained")
    for axes_row, entry in zip(axes, chosen):
        truth = entry["actual"].replace("_", " ")
        prediction = entry["noisy_prediction"].replace("_", " ")
        for j, ax in enumerate(axes_row):
            index = j // 2
            ax.imshow(np.array(entry["pixels"])[index, 0], cmap="gray", vmin=0, vmax=1)
            if j % 2:
                key = "true_class_maps" if same_target else "maps"
                cam = np.array(entry[key])[index, 0]
                ax.imshow(cam, cmap="magma", alpha=.62 * cam, vmin=0, vmax=1)
            ax.axis("off")
        clean_title = f"CAM target: {truth}" if same_target else "Clean Grad-CAM"
        noisy_title = f"CAM target: {truth}" if same_target else "Noisy Grad-CAM"
        for ax, label in zip(axes_row, (f"True: {truth}", clean_title,
                                       f"Noisy prediction: {prediction}", noisy_title)):
            ax.set_title(label, fontsize=9)
    fig.suptitle("Clean-correct images misclassified under severe noise")
    save(fig, directory, "07_gradcam_same_target" if same_target else "04_gradcam_failures")


def data_figure(data, directory, split_seed):
    images, labels, _, _, _ = load_data(data)
    test_ids = partition(labels, split_seed)[-1]
    keys = ["clean", "brightness_severe", "contrast_severe", "noise_severe", "blur_severe"]
    fig, axes = plt.subplots(6, len(keys), figsize=(8.7, 9.2), layout="constrained")
    for label, row in enumerate(axes):
        i = test_ids[labels[test_ids] == label][0]
        for key, ax in zip(keys, row):
            ax.imshow(corruption(images[i], SHIFTS[key], i), cmap="gray", vmin=0, vmax=255)
            ax.set_xticks([])
            ax.set_yticks([])
            if label == 0:
                ax.set_title(key.split("_")[0].capitalize())
        row[0].set_ylabel(CLASSES[label].replace("_", " "), rotation=0, ha="right", va="center")
    save(fig, directory, "00_neu_examples")


def method_figure(directory):
    fig, ax = plt.subplots(figsize=(12, 2.3), layout="constrained")
    ax.set(xlim=(0, 12), ylim=(0, 2))
    ax.axis("off")
    stages = [(1.45, "NEU defect images\nDecode and deduplicate"),
              (4.48, "Fixed stratified split\nNested 20%, 50%, 100% labels"),
              (7.51, "LBP and two CNNs\nAugment training images only"),
              (10.55, "Held-out evaluation\nClean + eight corruptions")]
    for x, label in stages:
        ax.text(x, 1.15, label, ha="center", va="center", fontsize=12,
                bbox=dict(boxstyle="round,pad=.65", facecolor="#EDF5F5", edgecolor="#4C777F"))
    for (left, _), (right, _) in zip(stages, stages[1:]):
        ax.annotate("", (right-1.38, 1.15), (left+1.37, 1.15),
                    arrowprops=dict(arrowstyle="->", color="#4C777F", lw=1.8))
    ax.text(7.51, .31, "CNN checkpoints selected using clean validation macro-F1",
            ha="center", color="#324C55", fontsize=10)
    save(fig, directory, "05_protocol")


def similarity_screen(data, results):
    manifest = read_csv(results / "manifest.csv")
    hashes, thumbnails, details = [], [], []
    for row in manifest:
        with Image.open(data / row["image"]) as source:
            image = source.convert("L")
        small = np.asarray(image.resize((9, 8), Image.Resampling.LANCZOS))
        hashes.append(int.from_bytes(np.packbits(small[:, 1:] > small[:, :-1]).tobytes(), "big"))
        thumbnails.append(np.asarray(image.resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float32))
        details.append(np.asarray(image, dtype=np.float32) -
                       np.asarray(image.filter(ImageFilter.GaussianBlur(3)), dtype=np.float32))
    matches = []
    for i, row in enumerate(manifest):
        for j, previous in enumerate(manifest[:i]):
            distance = (hashes[i] ^ hashes[j]).bit_count()
            if row["split"] == previous["split"] or distance > 2:
                continue
            matches.append(dict(
                image_a=row["image"], split_a=row["split"], image_b=previous["image"],
                split_b=previous["split"], dhash_hamming=distance,
                thumbnail_correlation=np.corrcoef(thumbnails[i].ravel(), thumbnails[j].ravel())[0, 1],
                detail_correlation=np.corrcoef(details[i].ravel(), details[j].ravel())[0, 1],
            ))
    if matches:
        matches.sort(key=lambda pair: pair["detail_correlation"], reverse=True)
        write_csv(results / "similarity_screen.csv", matches)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()
    metadata = json.loads((args.results / "run.json").read_text(encoding="utf-8"))
    metrics = read_csv(args.results / "metrics.csv")
    figures = args.results / "figures"
    figures.mkdir(exist_ok=True)
    summary = summarize(metrics)
    write_csv(args.results / "summary.csv", summary)
    budget_figure(summary, figures)
    shift_figure(metrics, figures)
    confusion_figure(read_csv(args.results / "predictions.csv"), figures, metadata["seeds"][0])
    with open_text(args.results / "gradcam.json") as stream:
        cams = json.load(stream)
    cam_figure(cams, figures)
    if cams and "true_class_maps" in cams[0]:
        cam_figure(cams, figures, same_target=True)
    data_figure(args.data, figures, metadata["split_seed"])
    method_figure(figures)
    similarity_screen(args.data, args.results)


if __name__ == "__main__":
    main()
