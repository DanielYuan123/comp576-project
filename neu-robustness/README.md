# Leakage-free, label-limited and shift-robust steel surface defect classification (NEU)
COMP/ELEC 576 Final Project, Fall 2026, Rice University. Team: Zihan Yuan, Rui Zeng, Xinmeng Hui, Magnus Xia.

## Data
NEU surface defect database images (1,800 grayscale 200x200, 6 classes x 300), taken from the public NEU-DET
image release mirrored at https://github.com/siddhartamukherjee/NEU-DET-Steel-Surface-Defect-Detection
(`IMAGES/` 1,770 + `Validation_Images/` 30). Class labels come from file names; bounding boxes are not used.

    git clone --depth 1 https://github.com/siddhartamukherjee/NEU-DET-Steel-Surface-Defect-Detection ext/neudet
    python prep_data.py            # -> neu.npz (checks 300/class, 200x200, grayscale)

## Pipeline (run in order)
| step | script | output |
|---|---|---|
| near-duplicate candidates (CNN embeddings, 8 flips/rotations) | `dup_audit.py` | `dup_pairs.npy` |
| pixel verification (high-pass NCC, 64-px patches) | `dup_verify2.py calib` / `dup_verify2.py run` | `dup_pairs_hp.npy` |
| random vs group-aware 70/15/15 splits + nested 20/50% label subsets | `make_splits.py` | `splits.json` |
| training + clean/corrupted evaluation | `train.py --arch --aug --budget --split --seed` | `runs/*.json` |
| experiment queue used for the poster | `queue.sh A|B|C` | |
| classical baseline (uniform LBP + RBF-SVM) | `classical.py` | `runs/classical_lbp_svm.json` |
| tables | `aggregate.py` | |
| figures | `fig_concept.py`, `fig_results.py`, `fig_arch_leak.py`, `fig_collapse.py`, `gradcam.py` | `figs/` |

ImageNet-1k weights (timm GitHub releases): resnet18_a1_0, resnet50_a1_0, efficientnet_b0_ra, mobilenetv3_large_100_ra;
TinyViT-5M (22k->1k distilled) from https://github.com/wkcn/TinyViT-model-zoo. Put them in `../weights/`.
Hardware used: 2 CPU cores, no GPU (hence 160x160 inputs; TinyViT uses 224x224).
