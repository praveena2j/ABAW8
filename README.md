# GRJCA and HGRJCA · Gated audio–visual fusion for emotion recognition

**When should a model keep the original face or voice features?** Cross-attention can help when the two streams complement each other. When one stream adds little, a model may benefit from retaining the original features. Our gates learn that choice separately for audio and video at each time step.

[Project page](https://praveena2j.github.io/grjca/) · [Open paper](https://openaccess.thecvf.com/content/CVPR2025W/ABAW/papers/Rajasekhar_United_we_stand_Divided_we_fall_Handling_Weak_Complementarity_for_CVPRW_2025_paper.pdf) · [DOI](https://doi.org/10.1109/CVPRW67362.2025.00573) · [BibTeX](Praveen-ABAW-2025.bib) · [Training guide](docs/training.md) · [Compare fusion methods](docs/comparison.md)

**[United We Stand, Divided We Fall: Handling Weak Complementarity for Audio-Visual Emotion Recognition in Valence-Arousal Space](https://doi.org/10.1109/CVPRW67362.2025.00573)**

**CVPR Workshops 2025 · [2nd place in the 8th ABAW valence–arousal challenge](https://affective-behavior-analysis-in-the-wild.github.io/8th/)**
DeepAVER CRIM · R. Gnana Praveen, Jahangir Alam and Eric Charton

[**Run in Colab**](https://colab.research.google.com/github/praveena2j/ABAW8/blob/main/notebooks/ABAW8_fusion.ipynb) · [PyTorch tutorial](https://praveena2j.github.io/grjca/pytorch-tutorial/) · [Interactive gates](https://praveena2j.github.io/grjca/gated-fusion/) · [Compare Aff-Wild2 scores](https://praveena2j.github.io/grjca/aff-wild2-results/) · [CCC calculator](https://praveena2j.github.io/grjca/ccc-calculator/)

![Two joint cross-attention steps produce features that the audio and visual gates combine with their original inputs.](docs/grjca.png)

[GRJCA](models/GRJCA.py) learns a weighted combination of the original features and both recursive attention outputs. [HGRJCA](models/HGRJCA.py) first gates features at each stage, then learns how to combine those stages. The released blocks take aligned sequences of features and return one fused feature vector per time step.

## Try both blocks on CPU

The [notebook](notebooks/ABAW8_fusion.ipynb) shows how to inspect the gates at a single time step and attach a two-output regression head. For a quick local check, use Python 3.12 in a clean environment. If you already have PyTorch installed, skip the install step.

```bash
git clone https://github.com/praveena2j/ABAW8.git
cd ABAW8
python -m pip install torch
python quickstart_fusion.py
```

The [example](quickstart_fusion.py) runs both modules on synthetic inputs and checks the output shape and gradients to each input. It uses random weights and needs no GPU, dataset or pretrained checkpoint. Tested on CPU with Python 3.12 and PyTorch 2.11.0.

### Use your own embeddings

```python
import torch
from models.GRJCA import GRJCA_cam
from models.HGRJCA import HGRJCA_cam

video = torch.randn(2, 300, 256)  # batch, time, visual channels
audio = torch.randn(2, 300, 128)  # same batch and time axis
block = HGRJCA_cam().cpu().eval()  # or GRJCA_cam()
with torch.no_grad():
    fused = block(video, audio)
print(fused.shape)  # torch.Size([2, 300, 384])
```

Replace the random tensors with aligned embeddings. The [temporal projections](models/dense_coattn.py) require **300 time steps**. Project other channel sizes to 256 for video and 128 for audio. Attach and train a prediction head for your task. The output above contains features, not emotion scores.

## Results on Aff-Wild2

[Table 2 of the paper](https://openaccess.thecvf.com/content/CVPR2025W/ABAW/papers/Rajasekhar_United_we_stand_Divided_we_fall_Handling_Weak_Complementarity_for_CVPRW_2025_paper.pdf#page=7) reports test concordance correlation coefficients (CCC). Higher is better. [Download the four rows as CSV](https://praveena2j.github.io/grjca/aff-wild2-results/aff-wild2-test.csv) or [export a two-model LaTeX comparison](https://praveena2j.github.io/grjca/aff-wild2-results/).

| Audio–visual model | Valence | Arousal |
| --- | ---: | ---: |
| RJCA, reimplemented | 0.537 | 0.576 |
| Dynamic cross-attention, reimplemented | 0.549 | 0.585 |
| GRJCA | 0.556 | 0.605 |
| **HGRJCA** | **0.561** | **0.620** |

HGRJCA improved on the reimplemented RJCA baseline by **0.024 for valence** and **0.044 for arousal**. The 2024 three-stream RJCMA system used text as well as audio and video.

**Challenge entry.** [Table 3](https://openaccess.thecvf.com/content/CVPR2025W/ABAW/papers/Rajasekhar_United_we_stand_Divided_we_fall_Handling_Weak_Complementarity_for_CVPRW_2025_paper.pdf#page=8) reports 0.561 / 0.620 for the team submission and labels that row GRJCA. Table 2 assigns that pair to HGRJCA. We use Table 2 for per-model comparisons and report the competition rank at team level. Section 5.3 describes model selection across six folds.

## Run a comparison or train on Aff-Wild2

- **Aligned features** · [Compare five fusion methods](docs/comparison.md) on your own embeddings under clean, noisy, masked, delayed and missing inputs. The script writes per-seed valence and arousal CCC to CSV.
- **Video and log-mel inputs** · [Set up the original training pipeline](docs/training.md) and select `--fusion grjca` or `--fusion hgrjca`. You will need the prepared data and pretrained backbones.
- **Questions and reproduction reports** · [Open an issue](https://github.com/praveena2j/ABAW8/issues). Include the block, input shapes, software versions and a minimal synthetic example. Keep restricted data and model files private.

## Related work

| Model | Research question |
| --- | --- |
| [JCA · CVPRW 2022](https://github.com/praveena2j/JointCrossAttentional-AV-Fusion) | How can joint audio–visual features guide each modality? |
| [Recursive joint attention · ICASSP 2023](https://github.com/praveena2j/RecurrentJointAttentionwithLSTMs) | How can repeated attention refine the two streams? |
| [RJCMA · CVPRW 2024](https://github.com/praveena2j/RJCMA) | How can recursive attention combine audio, video and text? |
| [DCA · ICME 2024](https://github.com/praveena2j/Dynamic-CrossAttention) | When should a gate retain an original feature? |

For experiments with incomplete facial annotations, see the [IEEE TAFFC review and interactive bibliography](https://github.com/praveena2j/awesome-Weakly-Supervised-Facial-Behavior-Analysis#classification-incomplete). It covers the supervision used to train facial models, a separate question from how to fuse audio and video.

## Citation

If you use GRJCA or HGRJCA, please cite the [CVPR Workshops paper](https://doi.org/10.1109/CVPRW67362.2025.00573). [Download RIS](Praveen-ABAW-2025.ris) or [BibTeX](Praveen-ABAW-2025.bib) for your reference manager. The [March preprint](https://arxiv.org/abs/2503.12261) uses an earlier title.

```bibtex
@inproceedings{praveen2025united,
  author    = {Praveen, R. Gnana and Alam, Jahangir and Charton, Eric},
  title     = {United We Stand, Divided We Fall: Handling Weak Complementarity for Audio-Visual Emotion Recognition in Valence-Arousal Space},
  booktitle = {2025 IEEE/CVF Conference on Computer Vision and Pattern Recognition Workshops (CVPRW)},
  year      = {2025},
  pages     = {5741--5751},
  doi       = {10.1109/CVPRW67362.2025.00573},
  url       = {https://doi.org/10.1109/CVPRW67362.2025.00573}
}
```

The preprocessing approach and training framework build on [sucv/ABAW3](https://github.com/sucv/ABAW3). We thank the authors and the [ABAW organizers](https://affective-behavior-analysis-in-the-wild.github.io/8th/).
