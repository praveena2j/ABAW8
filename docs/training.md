# Training with prepared Aff-Wild2 data

[Project overview](../README.md) · [Feature-only experiment](comparison.md) · [Paper, sections 4 and 5](https://openaccess.thecvf.com/content/CVPR2025W/ABAW/papers/Rajasekhar_United_we_stand_Divided_we_fall_Handling_Weak_Complementarity_for_CVPRW_2025_paper.pdf#page=5)

Use this path if you have authorized access to Aff-Wild2, the derived arrays and the pretrained visual and audio backbones. This repository contains the training code. It does not redistribute the videos, challenge labels, prepared metadata, trained challenge checkpoints or an end-to-end preprocessing pipeline. See the [ABAW challenge site](https://affective-behavior-analysis-in-the-wild.github.io/8th/) for data access and [ABAW3](https://github.com/sucv/ABAW3) for the upstream preprocessing framework. Check the split and feature conventions below before adapting older preprocessing scripts.

## Environment

Install a compatible pair of PyTorch and torchvision builds for your device in a separate environment, then install the remaining training dependencies.

```bash
python -m pip install numpy pandas scipy scikit-learn pillow tqdm matplotlib
python main.py --help
python -m unittest discover -s tests -v
```

The tests use synthetic inputs and stand-ins for the pretrained backbones. They cover the fusion paths and fold membership. Full training requires the external files below. Only load trusted pickle files and weights.

## Input layout

```text
data/
  dataset_info.pkl
  mean_std_info.pkl
  <data_folder>/<trial>/
    video.npy
    logmel.npy
    VA_continuous_label.npy
pretrained_model/
  res50_ir_0.887.pth
  vggish.pth
```

1. Align cropped RGB frames and log-mel windows on the label time axis. The [configuration](../configs.py) expects video frames of shape 48 × 48 × 3 and audio samples of shape 96 × 64 per step. Supply continuous labels in valence, arousal order. Check that required files exist and lengths match. The legacy [loader](../base/dataset.py) can return zeros for a missing file, including unlabeled test targets.
2. The metadata dictionary contains `data_folder` (relative to the dataset root) and aligned `trial`, `length` and `partition` lists. The [split code](../dataset.py) groups trials as train, validate and extra. Preserve the official order within each group. Fold 0 expects 356 training, 76 validation and 162 extra test entries. Folds 1–5 rotate only the six train/validation groups. Do not use evaluation labels to train or select models.
3. The training loader indexes `mean_std_info.pkl` by integer fold and then partition. Video and log-mel use their own transforms. The commands below explicitly omit the legacy BERT input. If restoring a previous run, keep its original modality list, statistics, paths and stamp.
4. Place the compatible backbone state dictionaries in the load directory. The [LFAN loaders](../models/model.py) expect the visual backbone state and the VGGish audio backbone state. Final challenge predictions also depend on model selection across folds.

## Select a fusion model

The two examples start independent runs. Replace the paths with your own. Choose one target at a time. The attention projections require 300 time steps.

```bash
python main.py --fusion grjca -emotion valence -folds_to_run 0 \
  -modality video logmel VA_continuous_label -stamp grjca_v \
  -dataset_path ./data -load_path ./pretrained_model -save_path ./runs

python main.py --fusion hgrjca -emotion arousal -folds_to_run 0 \
  -modality video logmel VA_continuous_label -stamp hgrjca_a \
  -dataset_path ./data -load_path ./pretrained_model -save_path ./runs
```

Use `-folds_to_run 0 1 2 3 4 5` for all six folds. The original GRJCA block remains the LFAN default. Hierarchical runs get a separate experiment name. Choose a fresh stamp for each new run to avoid overwriting outputs. To resume, repeat the exact command and add `-resume 1`. The experiment directory holds the training CSV, checkpoint and prediction files.

[Table 2](https://arxiv.org/pdf/2503.12261#page=7) identifies the official validation split as fold 0. Its HGRJCA validation values are 0.464 and 0.660. The preprint abstract quotes a different valence figure, 0.623, which also occurs in the recursion study. Keep those numbers separate when comparing results.
