import unittest

import torch
from compare_fusion import BLOCKS, ccc, conditions, compare


class ComparisonTest(unittest.TestCase):
    def test_ccc(self):
        y = torch.tensor([[-1., 1.], [1., -1.]])
        torch.testing.assert_close(ccc(y, y), torch.ones(2, dtype=torch.double))
        torch.testing.assert_close(ccc(-y, y), -torch.ones(2, dtype=torch.double))

    def test_inputs_and_timing(self):
        v, a = torch.ones(2, 300, 256), torch.ones(2, 300, 128)
        variants = {name: (x, y) for name, x, y in conditions(v, a, 3)}
        self.assertEqual(variants['audio_delay_5'][1][:, :5].count_nonzero(), 0)
        self.assertEqual(variants['video_mask_30'][0].count_nonzero(), 2 * 270 * 256)
        self.assertEqual(variants['missing_audio'][1].count_nonzero(), 0)
        self.assertTrue(v.all() and a.all())

    def test_synthetic_pipeline(self):
        def sample():
            return [torch.randn(2, 300, width).tanh() for width in (256, 128, 2)]
        torch.manual_seed(17)
        result = list(compare(sample(), sample(), seed=3, epochs=1, batch_size=2))
        self.assertEqual(len(result), 11 * len(BLOCKS))
        self.assertEqual({r[1] for r in result}, set(BLOCKS))
        for row in result:
            if row[2] == 'clean':
                self.assertEqual(row[-2:], [0., 0.])
