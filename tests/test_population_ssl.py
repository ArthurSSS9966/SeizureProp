"""Behavioral tests of population SSL data construction and transfer boundary."""
import unittest

import torch

from seizureprop.models.expanded_temporal_map import ExpandedTemporalMap
from seizureprop.training.population_ssl import PopulationPretrainer, embedding_masks, population_views


class PopulationSSLTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(17)

    def test_replacement_uses_same_channel_and_ensembles_are_disjoint(self):
        x = torch.arange(2 * 3 * 8 * 4).reshape(2, 3, 8, 4).float()
        swapped = torch.zeros(2, 8, dtype=torch.bool); swapped[:, 3] = True
        pair, corrupted = population_views(x, swapped)
        torch.testing.assert_close(pair[:, :4], x[:, 0, :4])
        torch.testing.assert_close(pair[:, 4:], x[:, 1, 4:])
        torch.testing.assert_close(corrupted[:, 3], x[:, 2, 3])
        torch.testing.assert_close(corrupted[:, :3], x[:, 0, :3])

    def test_gradients_only_reach_context_and_selected_temporary_heads(self):
        for objective in ['consistency', 'reconstruction']:
            with self.subTest(objective=objective):
                model = ExpandedTemporalMap(64, 64)
                before = {k: v.clone() for k, v in model.state_dict().items()}
                trainer = PopulationPretrainer(model.channel_context, objective)
                x = torch.randn(2, 3, 8, 64, requires_grad=True)
                swapped = torch.zeros(2, 8, dtype=torch.bool); swapped[:, 2] = True
                masks = embedding_masks(2, 8, 64, torch.Generator().manual_seed(3))
                optimizer = torch.optim.AdamW([p for p in trainer.parameters() if p.requires_grad], lr=.01)
                loss, _ = trainer(x, torch.tensor([1., 0.]), swapped, masks)
                loss.backward(); optimizer.step()
                self.assertIsNone(x.grad)
                self.assertTrue(torch.isfinite(loss))
                self.assertTrue(any(not torch.equal(before[k], v) for k,v in model.state_dict().items() if k.startswith('channel_context.')))
                self.assertTrue(all(torch.equal(before[k], v) for k,v in model.state_dict().items() if not k.startswith('channel_context.')))

    def test_permutation_equivariance_within_ensembles(self):
        model = ExpandedTemporalMap(64, 64)
        trainer = PopulationPretrainer(model.channel_context, 'consistency').eval()
        x = torch.randn(2, 3, 8, 64)
        swapped = torch.zeros(2, 8, dtype=torch.bool); swapped[:, 1] = True
        labels = torch.tensor([1., 0.])
        order = torch.tensor([2, 0, 3, 1, 7, 5, 4, 6])
        a, sa = trainer(x, labels, swapped)
        b, sb = trainer(x[:, :, order], labels, swapped[:, order])
        torch.testing.assert_close(a, b)
        torch.testing.assert_close(sa['time_score'], sb['time_score'])
        torch.testing.assert_close(sa['channel_score'][:, order], sb['channel_score'])

    def test_masks_exact_and_repeatable(self):
        a = embedding_masks(2, 8, 64, torch.Generator().manual_seed(3))
        b = embedding_masks(2, 8, 64, torch.Generator().manual_seed(3))
        for x, y in zip(a, b):
            self.assertTrue((x.sum(dim=-1) == 32).all())
            self.assertTrue(torch.equal(x, y))


if __name__ == '__main__':
    unittest.main()
