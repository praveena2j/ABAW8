"""Integration checks without loading private data or trained backbones."""

import unittest
from unittest.mock import patch

import torch
from torch import nn

from configs import config
from dataset import DataArranger
from models.model import LFAN


class TrainingTest(unittest.TestCase):
    def test_lfan_variants(self):
        # Stand-ins only for the two pretrained backbone outputs.
        with patch.object(LFAN, 'load_visual_backbone', return_value=nn.Flatten()), \
             patch.object(LFAN, 'load_audio_backbone', return_value=nn.Flatten()):
            for variant in ('grjca', 'hgrjca'):
                with self.subTest(variant=variant):
                    model = LFAN(config['backbone_settings'], modality=['video', 'logmel'],
                                 tcn_channel=config['tcn']['channels'], device='cpu')
                    if variant == 'grjca':
                        model.init()  # original default and checkpoint keys
                    else:
                        model.init(fusion=variant)
                    model.cpu().eval()
                    self.assertTrue(any(k.startswith(variant.upper() + '.') for k in model.state_dict()))
                    with torch.no_grad():
                        output = model({'video': torch.randn(1, 300, 1, 16, 32),
                                        'logmel': torch.randn(1, 8, 300, 16)})
                    self.assertEqual(output.shape, (1, 300, 1))
                    self.assertTrue(torch.isfinite(output).all())

    def test_six_disjoint_folds(self):
        info = dict(data_folder='trial_data', trial=list(map(str, range(594))),
                    length=[300] * 594, partition=['train'] * 356 +
                    ['validate'] * 76 + ['extra'] * 162)
        data = DataArranger(info, '.', debug=0)
        seen = set()
        for fold in range(6):
            parts = data.generate_partitioned_trial_list(300, 200, fold)
            ids = {k: {int(t[1]) for t in rows} for k, rows in parts.items()}
            self.assertEqual(ids['extra'], set(range(432, 594)))
            self.assertFalse(ids['train'] & ids['validate'])
            self.assertEqual(ids['train'] | ids['validate'], set(range(432)))
            if fold == 0:
                self.assertEqual(ids['validate'], set(range(356, 432)))
            self.assertFalse(seen & ids['validate'])
            seen.update(ids['validate'])
        self.assertEqual(seen, set(range(432)))
