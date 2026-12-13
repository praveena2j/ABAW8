# Compare fusion methods with aligned embeddings

[Back to the paper and code](../README.md) · [Python script](../compare_fusion.py)

This CPU experiment asks how a trained fusion block responds to controlled changes in held-out features. It uses a small prediction head and frozen input features. It is separate from the end-to-end Aff-Wild2 protocol and the published scores.

## Data

Create separate, subject-disjoint training and held-out NumPy archives. Each row should be one complete, non-overlapping window. Use the same time grid for every array. Use data you are authorized to process and keep the archives local.

| Key | Shape | Contents |
| --- | --- | --- |
| `video` | N × 300 × 256 | Visual embeddings before fusion |
| `audio` | N × 300 × 128 | Aligned audio embeddings before fusion |
| `va` | N × 300 × 2 | Valid continuous labels in [−1, 1], valence then arousal |

Exclude windows with padding or missing labels. Fit normalization and any channel projections on the training split only. Use an independent development split to choose training settings. The script loads each archive into CPU memory.

```python
import numpy as np

# Supply arrays that follow the table above.
np.savez("train.npz", video=train_video, audio=train_audio, va=train_labels)
np.savez("heldout.npz", video=test_video, audio=test_audio, va=test_labels)
```

From the repository root, run the following in an environment with PyTorch and NumPy.

```bash
python compare_fusion.py train.npz heldout.npz --epochs 10 --batch-size 8 --seeds 11 22 33 > scores.csv
```

## Protocol

Each seed uses the same training order, initial two-output linear head with tanh, Adam learning rate of 0.001 and mean squared error. Only clean windows are used for training. The comparison includes concatenation, one and two passes of the repository's joint attention (`jca_1`, `rjca_2`), GRJCA and HGRJCA. The one- and two-pass controls are local ablations. They do not reproduce the historical models or their training schedules.

| Condition | Change on the held-out set |
| --- | --- |
| Clean | Both streams unchanged |
| Audio noise | Add Gaussian noise scaled by 0.25, 0.5 or 1 × each window's audio RMS, using the same noise draw across levels and methods |
| Video mask | Zero the central 30 or 90 visual time steps |
| Audio delay | Delay by 5 or 20 steps, zero-fill the start and truncate the end |
| Missing stream | Zero the entire audio or visual input |
| Mismatch | Pair each window with the previous window's audio, cycling across the batch of held-out windows when N > 1 |

Feature masking approximates a loss of information. It cannot establish robustness to real face occlusion or to conflicting emotions. A mismatched window may have similar labels. For an actual disagreement study, annotate or select discordant clips independently and evaluate those clips separately.

## Read the CSV

Each row reports the model, seed, condition, valence CCC, arousal CCC and the two differences **clean CCC − condition CCC**. A positive drop indicates degradation. CCC is computed over all held-out time steps for each target using population moments. Report paired differences for each seed alongside their mean and spread. Keep the split, encoders, window definition, seeds, optimization budget and software versions with your results.

Run `python -m unittest discover -s tests -p 'test_comparison.py'` to check the pipeline on generated tensors. These checks carry no evidence about real-world accuracy.
