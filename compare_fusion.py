"""Compare fusion blocks on aligned features. See docs/comparison.md for the protocol."""

import argparse
import csv
import os
import sys
from contextlib import redirect_stdout

if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from models.av_crossatten import DCNLayer
from models.GRJCA import GRJCA_cam
from models.HGRJCA import HGRJCA_cam


class Baseline(nn.Module):
    def __init__(self, depth):
        super().__init__()
        self.attention = DCNLayer(256, 128, depth, 0.6) if depth else None

    def forward(self, video, audio):
        v, a = F.normalize(video, dim=-1), F.normalize(audio, dim=-1)
        if self.attention is not None:
            v_steps, a_steps = self.attention(v, a)
            v, a = v_steps[-1], a_steps[-1]
        return torch.cat((v, a), dim=-1)


BLOCKS = {'concat': lambda: Baseline(0), 'jca_1': lambda: Baseline(1),
          'rjca_2': lambda: Baseline(2), 'grjca': GRJCA_cam, 'hgrjca': HGRJCA_cam}


def load_windows(path):
    """All targets are valid, aligned, continuous valence and arousal pairs."""
    with np.load(path, allow_pickle=False) as data:
        arrays = []
        for key, width in [('video', 256), ('audio', 128), ('va', 2)]:
            x = torch.tensor(data[key], dtype=torch.float32)
            if x.ndim != 3 or x.shape[1:] != (300, width) or not len(x):
                raise ValueError(f'{path}: expected {key} shape [N, 300, {width}], N > 0')
            if not torch.isfinite(x).all() or (arrays and len(x) != len(arrays[0])):
                raise ValueError(f'{path}: nonfinite values or inconsistent window count')
            arrays.append(x)
    if arrays[-1].abs().max() > 1:
        raise ValueError('Expected valid valence/arousal in [-1, 1]. Exclude unlabeled windows.')
    return arrays


def ccc(pred, target):
    x, y = pred.double().reshape(-1, 2), target.double().reshape(-1, 2)
    xc, yc = x - x.mean(0), y - y.mean(0)
    denominator = xc.square().mean(0) + yc.square().mean(0) + (x.mean(0) - y.mean(0)).square()
    if (denominator == 0).any() or not torch.isfinite(x).all():
        raise ValueError('Undefined CCC or nonfinite predictions')
    return 2 * (xc * yc).mean(0) / denominator


def conditions(video, audio, seed):
    yield 'clean', video, audio
    noise = torch.randn(audio.shape, generator=torch.Generator().manual_seed(seed))
    rms = audio.square().mean((1, 2), keepdim=True).sqrt()
    for level in (0.25, 0.5, 1.0):
        yield f'audio_noise_{level}', video, audio + noise * rms * level
    for length in (30, 90):
        masked = video.clone()
        start = (300 - length) // 2
        masked[:, start:start + length] = 0
        yield f'video_mask_{length}', masked, audio
    for lag in (5, 20):
        delayed = torch.zeros_like(audio)
        delayed[:, lag:] = audio[:, :-lag]
        yield f'audio_delay_{lag}', video, delayed
    yield 'missing_audio', video, torch.zeros_like(audio)
    yield 'missing_video', torch.zeros_like(video), audio
    if len(audio) > 1:
        yield 'mismatched_windows', video, audio.roll(1, 0)


def compare(train, test, seed, epochs, batch_size):
    v, a, y = train
    for name, make in BLOCKS.items():
        torch.manual_seed(seed)
        with redirect_stdout(sys.stderr):  # original blocks print initialization info
            model = make().cpu()
        torch.manual_seed(seed)
        head = nn.Sequential(nn.Linear(384, 2), nn.Tanh())
        optimizer = torch.optim.Adam([*model.parameters(), *head.parameters()], lr=1e-3)
        generator = torch.Generator().manual_seed(seed)
        for _ in range(epochs):
            for idx in torch.randperm(len(y), generator=generator).split(batch_size):
                optimizer.zero_grad()
                loss = F.mse_loss(head(model(v[idx], a[idx])), y[idx])
                loss.backward()
                optimizer.step()
        model.eval()
        head.eval()
        with torch.no_grad():
            for condition, video, audio in conditions(test[0], test[1], seed):
                pred = torch.cat([head(model(vb, ab)) for vb, ab in
                                  zip(video.split(batch_size), audio.split(batch_size))])
                score = ccc(pred, test[2])
                if condition == 'clean':
                    clean = score
                yield [seed, name, condition, *score.tolist(), *(clean - score).tolist()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('train')
    parser.add_argument('heldout')
    parser.add_argument('--seeds', type=int, nargs='+', default=[11, 22, 33])
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--batch-size', type=int, default=8)
    args = parser.parse_args()
    if os.path.samefile(args.train, args.heldout):
        parser.error('Use separate training and held-out files')
    if min(args.epochs, args.batch_size) < 1:
        parser.error('Choose a positive epoch count and batch size')
    train, test = load_windows(args.train), load_windows(args.heldout)
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow(['seed', 'model', 'condition', 'valence_ccc', 'arousal_ccc',
                     'valence_drop', 'arousal_drop'])
    for seed in args.seeds:
        writer.writerows(compare(train, test, seed, args.epochs, args.batch_size))


if __name__ == '__main__':
    main()
