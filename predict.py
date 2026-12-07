"""Classify one NEU defect crop with a fine-tuned checkpoint."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from experiment import CLASSES, SIZE, build_model, normalize


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("image", type=Path)
    args = parser.parse_args()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if checkpoint["classes"] != list(CLASSES) or checkpoint["input_size"] != SIZE:
        raise ValueError("Checkpoint does not use the expected NEU classes and input size")
    model, _ = build_model(checkpoint["architecture"], None)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    with Image.open(args.image) as source:
        gray = source.convert("L").resize((SIZE, SIZE), Image.Resampling.BILINEAR)
    image = torch.from_numpy(np.array(gray)).float()[None, None] / 255
    probabilities = model(normalize(image)).softmax(dim=1)[0]
    for index in probabilities.argsort(descending=True).tolist():
        print(f"{CLASSES[index]}\t{probabilities[index]:.4f}")


if __name__ == "__main__":
    main()
