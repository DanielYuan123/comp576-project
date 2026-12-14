# Steel surface defect classification under limited labels

COMP/ELEC 576 · Rice University · Fall 2026  
Zihan Yuan, Rui Zeng, Xinmeng Hui, and Magnus Xia

## Final poster and report code: `neu-robustness/`

The code and results behind the final poster and report ("Beyond 99% accuracy: leakage-free, label-limited and
shift-robust steel surface defect classification") are in [`neu-robustness/`](neu-robustness/). That folder contains
the near-duplicate audit, the leakage-free group split, training of all 61 models (7 augmentation policies x 3 label
budgets, 5 pretrained architectures, 2 baselines), the 12-condition corruption benchmark, Grad-CAM, the per-run results
in `runs/`, the aggregated numbers in `final_numbers.txt` and all figures. See [`neu-robustness/README.md`](neu-robustness/README.md)
for the steps to reproduce them.

The rest of this repository holds an earlier experiment (8-epoch protocol, MixUp/CutMix, MobileNetV3-Small),
described below.

## Results and poster

- [Results summary](results/summary.csv), [metrics by run and condition](results/metrics.csv), and [run metadata](results/run.json)
- [Poster PDF](poster.pdf), [poster PNG](poster.png), and [revised proposal](proposal.pdf)
- [Figures](results/figures) and [dataset split manifest](results/manifest.csv)

The 99 fits cover three training-label budgets and three random seeds. At 20% of the training pool, ResNet-18 with MixUp achieved 63.5% mean corrupted macro-F1, compared with 61.2% for geometry alone and 53.4% for the unaugmented model. The average weights all eight synthetic corruption conditions equally.

The original experiment was run with the training code published in commit `03d83f17b9714f72f83ef0b57363f5991b7728c4`. Its fixed split seed was 576, with 8 epochs, batch size 48, AdamW at 0.001, weight decay 0.01, and all three label budgets and five CNN policies. The original [run metadata](results/run.json) predates the expanded fields in the current evaluator.

Rebuild the original figures from the published [predictions](results/predictions.csv.gz) and [Grad-CAM source data](results/gradcam.json.gz) without rerunning training. The figure script reads compressed files directly.

```powershell
python fetch_dataset.py ../neu-mirror --verify-only
python figures.py --data ../neu-mirror --results results
```

## Follow-up experiments

The 30-epoch comparisons hold the split, 20% training pool, seeds, optimizer and validation rule fixed within each architecture. The fixed-step comparison instead uses 216 planned steps and checks validation every 27 steps at both label budgets. The logs record successful AMP updates when overflow causes a step to be skipped.

```powershell
python experiment.py --data ../neu-mirror --weights ../weights --out followup/long-mobile --architectures mobilenet --budgets 20 --policies geometry cutmix --epochs 30
python experiment.py --data ../neu-mirror --weights ../weights --out followup/long-resnet --architectures resnet18 --budgets 20 --policies geometry mixup --epochs 30
python experiment.py --data ../neu-mirror --weights ../weights --out followup/fixed-steps --architectures resnet18 --budgets 20 100 --policies geometry mixup --max-steps 216
python experiment.py --data ../neu-mirror --weights ../weights --out followup/cam-reference --architectures resnet18 --budgets 20 --policies none --seeds 11 --save-checkpoints
foreach ($split in 577, 578) {
    python experiment.py --data ../neu-mirror --weights ../weights --out "followup/split-$split-mobile" --split-seed $split --architectures mobilenet --budgets 20 --policies geometry cutmix
    python experiment.py --data ../neu-mirror --weights ../weights --out "followup/split-$split-resnet" --split-seed $split --architectures resnet18 --budgets 20 --policies geometry mixup
}
python followup_figures.py
```

Use fresh output paths when reproducing these runs. The [follow-up analysis](followup/index.html) gives the main findings. The [paired comparisons](followup/paired_comparisons.csv) and [split sensitivity results](followup/split_sensitivity.csv) report macro-F1 in percentage units. The [learning curves](followup/learning_curves.svg) show the mean and sample standard deviation across the three seeds. Per-run folders contain metrics, training logs and split manifests.

The [20%-labels, seed-11 unaugmented ResNet-18 checkpoint](models/resnet18-none-20-seed11.pth) reproduces all 2,430 original class predictions for the configuration used in the poster confusion matrix. Its [new Grad-CAM archive](followup/cam-reference/gradcam.json.gz) contains both predicted-class maps and true-class maps from the final ResNet block, normalized per image.

## Data and trained models

Fetch the pinned image folders and verify all 1,800 decoded images against the manifests:

```powershell
python fetch_dataset.py ../neu-mirror
```

For an existing copy, add `--verify-only`. The publisher and community mirror provide the image downloads. The repository includes the split manifest and pixel checksums.

Two fine-tuned classification checkpoints use the full training pool and seed 11. Each was exported from a follow-up run that matched all 2,430 corresponding original test predictions.

- [ResNet-18 with MixUp](models/resnet18-mixup-100-seed11.pth)
- [MobileNetV3-Small with photometric augmentation](models/mobilenet-photo-100-seed11.pth)

Inference runs on CPU using the checkpoint alone:

```powershell
python predict.py models/resnet18-mixup-100-seed11.pth ../neu-mirror/IMAGES/crazing_1.jpg
```

## Reproduce the experiment

Use Python 3.10–3.12 with an NVIDIA CUDA-capable GPU. Install PyTorch 2.6.0 and torchvision 0.21.0 with CUDA support before installing the requirements. The measured run used CUDA 12.4 on an RTX 4060 Laptop GPU.

1. Clone the [NEU-DET community mirror](https://github.com/siddhartamukherjee/NEU-DET-Steel-Surface-Defect-Detection) at commit `351bee21b56bbf97a1e1d18262bceb202eb7ef41`. Both `IMAGES` and `Validation_Images` are needed. The image filenames supply class labels. The project pools both folders and creates its own split. See the [original NEU surface defect database](https://faculty.neu.edu.cn/songkc/en/zdylm/263265/) for the benchmark documentation.
2. Download [ResNet-18 ImageNet weights](https://download.pytorch.org/models/resnet18-f37072fd.pth) and [MobileNetV3-Small ImageNet weights](https://download.pytorch.org/models/mobilenet_v3_small-047dcff4.pth) to a weights directory. File names must match the download links. The SHA-256 values are `f37072fd47e89c5e827621c5bafa7500819f7896bbacec160b1a16c560e07ec` and `047dcff4addef86ea5bc2eff13c9614dc11f47ab1160d0a71a25e7db994f4e1f`, respectively.
3. Run from this repository root.

```powershell
python -m pip install -r requirements.txt
python experiment.py --data ../neu-mirror --weights ../weights --out results-reproduced
python figures.py --data ../neu-mirror --results results-reproduced
```

Use a fresh output directory for each training run. `run.json` is written after all configurations finish. The manifest records file identities, decoded image hashes and splits. `metrics.csv` reports metrics for each run and corruption. `predictions.csv` contains the class predictions. `summary.csv` and `figures/` are generated by the second command.

Add `--save-checkpoints` to export CNN checkpoints. For a single representative model, combine it with `--architectures resnet18 --policies mixup --budgets 100 --seeds 11`.

## Design

- One fixed stratified 70/15/15 split after removing pixel-identical images. The 20%, 50%, and 100% training subsets are nested and matched across architectures and policies within each seed. Percentages refer to the training pool only.
- ResNet-18 and MobileNetV3-Small each use no augmentation, geometry, geometry plus brightness/contrast, geometry plus MixUp, or geometry plus CutMix. The reference texture baseline uses local binary pattern histograms and ridge regression. Three seeds and three label budgets give 99 fits.
- CNNs use 128 × 128 triplicated grayscale inputs, ImageNet normalization, AdamW, learning rate 0.001, weight decay 0.01, batch size 48, and eight epochs. Retain the highest clean validation macro-F1 checkpoint, with ties resolved by lower validation cross-entropy and then earlier epoch. Geometry and brightness/contrast settings are sampled per minibatch. Epochs are matched across policies at each budget, so update count varies across budgets.
- Test images are reused under clean and eight deterministic shifted conditions. Brightness factors are 0.75 and 0.50, contrast factors are 0.70 and 0.40, additive Gaussian noise has SD 0.06 or 0.14 on a 0–1 scale, and Gaussian blur radii are 1.5 and 3.5 source pixels. The original image grid is corrupted before downsampling.
- Define mean corrupted macro-F1 as the unweighted mean over all eight shifted conditions. Define the drop in percentage points as clean macro-F1 minus mean corrupted macro-F1. Error bars show sample SD across three seeds on one split. The sampled training subset also varies with seed at the two lower budgets.

The dataset consists of defect crops and synthetic shifts model a limited set of acquisition changes. Cross-factory generalization, defect-free false-alarm rate and localization require dedicated evaluation.
