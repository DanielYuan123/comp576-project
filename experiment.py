import argparse
import csv
import hashlib
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
import torch
from torch import nn
from torch.nn import functional as F
from torchvision import models
from torchvision.transforms import functional as TF

CLASSES = ("crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches")
POLICIES = ("none", "geometry", "photo", "mixup", "cutmix")
SHIFTS = {
    "clean": None,
    "brightness_mild": ("brightness", .75), "brightness_severe": ("brightness", .5),
    "contrast_mild": ("contrast", .7), "contrast_severe": ("contrast", .4),
    "noise_mild": ("noise", .06), "noise_severe": ("noise", .14),
    "blur_mild": ("blur", 1.5), "blur_severe": ("blur", 3.5),
}
SIZE = 128
SEEDS = (11, 22, 33)
ARCHITECTURES = ("resnet18", "mobilenet", "lbp")


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_data(root):
    paths = sorted([*root.glob("IMAGES/*.jpg"), *root.glob("Validation_Images/*.jpg")])
    images, labels, hashes = [], [], []
    for path in paths:
        label = path.stem.rsplit("_", 1)[0]
        with Image.open(path) as image:
            if image.size != (200, 200) or image.mode not in ("L", "RGB"):
                raise ValueError(f"Unexpected format: {path}")
            gray = image.convert("L")
            hashes.append(hashlib.sha256(gray.tobytes()).hexdigest())
            images.append(gray)
            labels.append(CLASSES.index(label))
    if Counter(labels) != {i: 300 for i in range(len(CLASSES))}:
        raise ValueError(f"Expected 300 images per class, got {Counter(labels)}")
    groups = {}
    for i, pixel_hash in enumerate(hashes):
        groups.setdefault(pixel_hash, []).append(i)
    keep = [indices[0] for indices in groups.values()
            if len({labels[i] for i in indices}) == 1]
    dropped = [dict(image=paths[i].relative_to(root).as_posix(), label=CLASSES[labels[i]],
                    pixel_sha256=hashes[i]) for i in sorted(set(range(len(paths))) - set(keep))]
    return ([images[i] for i in keep], np.array([labels[i] for i in keep]),
            [paths[i].relative_to(root).as_posix() for i in keep], [hashes[i] for i in keep], dropped)


def partition(labels, split_seed=576):
    rng = np.random.default_rng(split_seed)
    parts = [[], [], []]
    for label in range(len(CLASSES)):
        indices = rng.permutation(np.flatnonzero(labels == label))
        for part, group in zip(parts, np.split(indices, [round(.70*len(indices)), round(.85*len(indices))])):
            part.extend(group.tolist())
    return [np.array(part) for part in parts]


def corruption(image, shift, sample_id):
    if shift is None:
        return image
    kind, value = shift
    if kind == "brightness":
        return ImageEnhance.Brightness(image).enhance(value)
    if kind == "contrast":
        return ImageEnhance.Contrast(image).enhance(value)
    if kind == "blur":
        return image.filter(ImageFilter.GaussianBlur(value))
    rng = np.random.default_rng(576000 + sample_id)
    pixels = np.asarray(image, dtype=np.float32) / 255
    noisy = np.clip(pixels + rng.normal(0, value, pixels.shape), 0, 1)
    return Image.fromarray(np.rint(noisy * 255).astype(np.uint8))


def stack_images(images, indices, shift=None):
    pixels = [np.asarray(corruption(images[i], shift, i).resize(
        (SIZE, SIZE), Image.Resampling.BILINEAR)) for i in indices]
    return torch.from_numpy(np.stack(pixels)).unsqueeze(1).cuda().float() / 255


def normalize(images):
    mean = images.new_tensor([.485, .456, .406])[None, :, None, None]
    std = images.new_tensor([.229, .224, .225])[None, :, None, None]
    return ((images - mean) / std).contiguous(memory_format=torch.channels_last)


def augment(images, policy, rng):
    if policy == "none":
        return images
    if rng.random() < .5:
        images = images.flip(-1)
    if rng.random() < .5:
        images = images.flip(-2)
    images = TF.rotate(images, float(rng.uniform(-10, 10)),
                       interpolation=TF.InterpolationMode.BILINEAR, fill=.5)
    if policy == "photo":
        mean = images.mean(dim=(-2, -1), keepdim=True)
        images = ((images - mean) * rng.uniform(.65, 1.35) + mean)
        images = (images * rng.uniform(.55, 1.35)).clamp(0, 1)
    return images


def mix_batch(images, targets, policy, rng):
    if policy not in ("mixup", "cutmix"):
        return images, targets, 1.0
    order = torch.randperm(len(images), device=images.device)
    if policy == "mixup":
        ratio = rng.beta(.4, .4)
        return ratio * images + (1 - ratio) * images[order], targets[order], ratio
    half = int(SIZE * np.sqrt(1 - rng.beta(1, 1)) / 2)
    x, y = rng.integers(0, SIZE, 2)
    x0, x1 = max(x - half, 0), min(x + half, SIZE)
    y0, y1 = max(y - half, 0), min(y + half, SIZE)
    mixed = images.clone()
    mixed[:, :, y0:y1, x0:x1] = images[order, :, y0:y1, x0:x1]
    return mixed, targets[order], 1 - (x1 - x0) * (y1 - y0) / SIZE**2


def build_model(architecture, weights):
    if architecture == "resnet18":
        model = models.resnet18()
        if weights is not None:
            model.load_state_dict(torch.load(weights / "resnet18-f37072fd.pth", weights_only=True))
        model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
        cam_layer = model.layer4
    else:
        model = models.mobilenet_v3_small()
        if weights is not None:
            model.load_state_dict(torch.load(weights / "mobilenet_v3_small-047dcff4.pth", weights_only=True))
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, len(CLASSES))
        cam_layer = model.features[-1]
    return model.to(memory_format=torch.channels_last), cam_layer


def metrics(targets, predictions):
    n = len(CLASSES)
    matrix = np.bincount(n * targets + predictions, minlength=n*n).reshape(n, n)
    correct = np.diag(matrix)
    f1 = 2 * correct / np.maximum(matrix.sum(0) + matrix.sum(1), 1)
    recall = correct / np.maximum(matrix.sum(1), 1)
    return correct.sum() / matrix.sum(), f1.mean(), recall


@torch.no_grad()
def predict(model, images):
    with torch.autocast("cuda", dtype=torch.float16):
        return torch.cat([model(normalize(batch)).float() for batch in images.split(64)])


def train(architecture, policy, seed, weights, train_x, train_y, val_x, val_y,
          epochs, max_steps=None):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model, layer = build_model(architecture, weights)
    model.cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
    scaler = torch.amp.GradScaler("cuda")
    best_key = (-1.0, float("-inf"))
    batches_per_epoch = len(train_x) // 48 + (len(train_x) % 48 > 1)
    interval = 27 if max_steps is not None else batches_per_epoch
    total_steps = max_steps if max_steps is not None else epochs * batches_per_epoch

    def batches():
        while True:
            for indices in torch.randperm(len(train_x), device="cuda").split(48):
                if len(indices) > 1:
                    yield indices

    iterator = batches()
    history = []
    processed = 0
    updates = 0
    started = time.perf_counter()
    for step in range(1, total_steps + 1):
        if (step - 1) % interval == 0:
            model.train()
            interval_losses = []
            interval_images = 0
        indices = next(iterator)
        images, labels = augment(train_x[indices], policy, rng), train_y[indices]
        images, labels2, ratio = mix_batch(images, labels, policy, rng)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(normalize(images))
            loss = ratio * F.cross_entropy(logits, labels)
            if ratio < 1:
                loss = loss + (1 - ratio) * F.cross_entropy(logits, labels2)
        scaler.scale(loss).backward()
        old_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        updates += int(scaler.get_scale() >= old_scale)
        interval_losses.append(loss.detach() * len(indices))
        interval_images += len(indices)
        processed += len(indices)
        if step % interval and step != total_steps:
            continue
        model.eval()
        logits = predict(model, val_x)
        score = metrics(val_y.cpu().numpy(), logits.argmax(1).cpu().numpy())[1]
        key = (score, -F.cross_entropy(logits, val_y).item())
        history.append(dict(epoch=(step + batches_per_epoch - 1) // batches_per_epoch,
                            steps=step, optimizer_updates=updates, images_processed=processed,
                            training_loss=torch.stack(interval_losses).sum().item() / interval_images,
                            validation_f1=float(score), validation_loss=-key[1],
                            learning_rate=optimizer.param_groups[0]["lr"],
                            elapsed_seconds=time.perf_counter() - started))
        if key > best_key:
            best_key = key
            best_epoch = history[-1]["epoch"]
            best_step = step
            best_state = {name: value.detach().clone() for name, value in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model, layer, best_epoch, best_key[0], best_step, history


@torch.no_grad()
def lbp_features(images):
    center = images[:, 0, 1:-1, 1:-1]
    codes = torch.zeros_like(center, dtype=torch.long)
    for bit, (y, x) in enumerate(((0,0),(0,1),(0,2),(1,2),(2,2),(2,1),(2,0),(1,0))):
        neighbor = images[:, 0, y:y+SIZE-2, x:x+SIZE-2]
        codes += (neighbor >= center).long() << bit
    parts = [codes, *(cell for row in codes.chunk(2, 1) for cell in row.chunk(2, 2))]
    histograms = []
    for part in parts:
        ids = part.reshape(len(codes), -1)
        counts = torch.zeros(len(codes), 256, device=images.device)
        counts.scatter_add_(1, ids, torch.ones_like(ids, dtype=torch.float32))
        histograms.append((counts / ids.shape[1]).sqrt())
    return torch.cat(histograms, dim=1) / np.sqrt(len(parts))


def grad_cam(model, layer, images, predictions):
    activation = []
    hook = layer.register_forward_hook(lambda _layer, _input, output: activation.append(output))
    try:
        logits = model(normalize(images))
        chosen = logits.gather(1, predictions[:, None]).sum()
        gradient = torch.autograd.grad(chosen, activation[0])[0]
        weights = gradient.mean(dim=(2, 3), keepdim=True)
        maps = (weights * activation[0]).sum(dim=1, keepdim=True).relu()
        maps = F.interpolate(maps, size=(SIZE, SIZE), mode="bilinear", align_corners=False)
        return (maps / maps.amax(dim=(2, 3), keepdim=True).clamp_min(1e-12)).detach().cpu().numpy()
    finally:
        hook.remove()


def run(args):
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out / "manifest.csv").exists():
        raise FileExistsError(f"Use a fresh output directory: {args.out}")
    images, labels, names, hashes, dropped = load_data(args.data)
    if dropped:
        write_csv(args.out / "duplicates_removed.csv", dropped)
    train_ids, val_ids, test_ids = partition(labels, args.split_seed)
    write_csv(args.out / "manifest.csv", [
        dict(image=names[i], label=CLASSES[labels[i]], split=split, pixel_sha256=hashes[i])
        for split, indices in zip(("train", "validation", "test"), (train_ids, val_ids, test_ids))
        for i in indices])
    dataset_x = stack_images(images, np.arange(len(images)))
    dataset_y = torch.from_numpy(labels).cuda()
    val_x, val_y = dataset_x[val_ids], dataset_y[val_ids]
    test = {key: stack_images(images, test_ids, shift) for key, shift in SHIFTS.items()}
    test_y = labels[test_ids]
    classical_test = {key: lbp_features(value) for key, value in test.items()}
    rows, predictions, cams, curves = [], [], [], []
    for seed in args.seeds:
        rng = np.random.default_rng(seed)
        nested = [rng.permutation(train_ids[labels[train_ids] == label])
                  for label in range(len(CLASSES))]
        for budget in args.budgets:
            selected = np.concatenate([group[:round(len(group)*budget/100)] for group in nested])
            train_x, train_y = dataset_x[selected], dataset_y[selected]
            grid = [(arch, policy) for arch in args.architectures
                    for policy in (("none",) if arch == "lbp" else args.policies)]
            for arch, policy in grid:
                start = time.perf_counter()
                if arch == "lbp":
                    features = lbp_features(train_x)
                    targets = F.one_hot(train_y, len(CLASSES)).float()
                    gram = features @ features.T
                    dual = torch.linalg.solve(gram + .01 * torch.eye(len(features), device="cuda"), targets)
                    weights = features.T @ dual
                    best_epoch, val_f1 = 0, metrics(
                        val_y.cpu().numpy(), (lbp_features(val_x) @ weights).argmax(1).cpu().numpy())[1]
                    parameter_count = weights.numel()
                    best_step = 0
                else:
                    model, layer, best_epoch, val_f1, best_step, history = train(
                        arch, policy, seed, args.weights, train_x, train_y, val_x, val_y,
                        args.epochs, args.max_steps)
                    parameter_count = sum(p.numel() for p in model.parameters())
                torch.cuda.synchronize()
                seconds = time.perf_counter() - start
                identity = dict(architecture=arch, policy=policy, budget=budget, seed=seed)
                if arch != "lbp":
                    curves.extend(dict(**identity, **point) for point in history)
                if args.save_checkpoints and arch != "lbp":
                    checkpoint_dir = args.out / "checkpoints"
                    checkpoint_dir.mkdir(exist_ok=True)
                    torch.save(dict(**identity, epoch=best_epoch, steps=best_step, classes=list(CLASSES),
                                    input_size=SIZE, validation_f1=float(val_f1),
                                    state_dict={k: v.cpu() for k, v in model.state_dict().items()}),
                               checkpoint_dir / f"{arch}-{policy}-{budget}-seed{seed}.pth")
                per_condition = {}
                for condition, batch in test.items():
                    logits = classical_test[condition] @ weights if arch == "lbp" else predict(model, batch)
                    pred = logits.argmax(1).cpu().numpy()
                    per_condition[condition] = pred
                    accuracy, f1, recall = metrics(test_y, pred)
                    rows.append(dict(**identity, condition=condition, accuracy=accuracy, macro_f1=f1,
                                     validation_f1=val_f1, checkpoint_epoch=best_epoch, checkpoint_step=best_step,
                                     training_seconds=seconds, parameters=parameter_count,
                                     **{f"recall_{label}": r for label, r in zip(CLASSES, recall)}))
                    predictions.extend(dict(**identity, condition=condition, image=names[i],
                                            actual=CLASSES[y], predicted=CLASSES[p])
                                       for i, y, p in zip(test_ids, test_y, pred))
                if seed == SEEDS[0] and budget == 20 and arch == "resnet18" and policy in ("none", "photo"):
                    # Select the first clean-correct to severe-noise-wrong case per true class.
                    clean, noisy = per_condition["clean"], per_condition["noise_severe"]
                    for label in range(len(CLASSES)):
                        failures = np.flatnonzero((test_y == label) & (clean == label) & (noisy != label))
                        if failures.size:
                            idx = failures[0]
                            pair = torch.cat([test["clean"][idx:idx+1], test["noise_severe"][idx:idx+1]])
                            targets = torch.tensor([clean[idx], noisy[idx]], device="cuda")
                            maps = grad_cam(model, layer, pair, targets)
                            truth_maps = grad_cam(model, layer, pair, torch.full_like(targets, label))
                            cams.append(dict(policy=policy, image=names[test_ids[idx]], actual=CLASSES[label],
                                             noisy_prediction=CLASSES[noisy[idx]], pixels=pair.cpu().numpy().tolist(),
                                             maps=maps.tolist(), true_class_maps=truth_maps.tolist()))
                write_csv(args.out / "metrics.csv", rows)
                print(f"{seed} {budget:3d}% {arch:10s} {policy:8s} val F1={val_f1:.3f} ({seconds:.1f}s)", flush=True)
    write_csv(args.out / "predictions.csv", predictions)
    if curves:
        write_csv(args.out / "learning_curves.csv", curves)
    (args.out / "gradcam.json").write_text(json.dumps(cams), encoding="utf-8")
    (args.out / "run.json").write_text(json.dumps(dict(
        epochs=args.epochs, input_size=SIZE, seeds=args.seeds, architectures=args.architectures,
        budgets=args.budgets, policies=args.policies,
        split_seed=args.split_seed, max_steps=args.max_steps, batch_size=48,
        optimizer="AdamW", learning_rate=.001, weight_decay=.01,
        shifts=SHIFTS, torch=torch.__version__,
        device=torch.cuda.get_device_name()), indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--split-seed", type=int, default=576)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--architectures", choices=ARCHITECTURES, nargs="+", default=ARCHITECTURES)
    parser.add_argument("--budgets", type=int, choices=(20, 50, 100), nargs="+", default=(20, 50, 100))
    parser.add_argument("--policies", choices=POLICIES, nargs="+", default=POLICIES)
    parser.add_argument("--save-checkpoints", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1 or (args.max_steps is not None and args.max_steps < 1):
        parser.error("Training budgets must be positive")
    run(args)
