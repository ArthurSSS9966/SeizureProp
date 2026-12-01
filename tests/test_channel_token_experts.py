"""Scientific contracts for independent baseline-calibrated token experts."""
from __future__ import annotations

import unittest

import torch

from seizureprop.models.channel_token_experts import (
    TokenOnsetExpert,
    TokenParticipationExpert,
)


class ChannelTokenContracts(unittest.TestCase):
    def setUp(self) -> None:
        torch.set_num_threads(1)
        torch.manual_seed(17)
        self.features = torch.randn(5, 12, 17)
        self.calibration = torch.randn(5, 20, 17)

    def test_output_shapes_and_variable_channel_count(self) -> None:
        participation = TokenParticipationExpert(width=8).eval()
        onset = TokenOnsetExpert(width=8).eval()
        self.assertEqual(participation(self.features, self.calibration).shape, (5, 12))
        self.assertEqual(onset(self.features, self.calibration).shape, (5,))
        self.assertEqual(participation(self.features[:1], self.calibration[:1]).shape, (1, 12))
        self.assertEqual(onset(self.features[:1, :1], self.calibration[:1]).shape, (1,))

    def test_channel_permutation_equivariance(self) -> None:
        order = torch.tensor([3, 0, 4, 1, 2])
        for cls in (TokenParticipationExpert, TokenOnsetExpert):
            model = cls(width=8).eval()
            expected = model(self.features, self.calibration)[order]
            actual = model(self.features[order], self.calibration[order])
            torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)

    def test_baseline_changes_identity_arm_but_not_null_arm(self) -> None:
        changed = self.calibration * 2 + 7
        for cls in (TokenParticipationExpert, TokenOnsetExpert):
            identity = cls(width=8, use_identity=True).eval()
            null = cls(width=8, use_identity=False).eval()
            self.assertFalse(torch.allclose(
                identity(self.features, self.calibration), identity(self.features, changed)))
            torch.testing.assert_close(
                null(self.features, self.calibration), null(self.features, changed),
                atol=0, rtol=0,
            )

    def test_null_and_identity_have_identical_initial_parameterization(self) -> None:
        for cls in (TokenParticipationExpert, TokenOnsetExpert):
            torch.manual_seed(42)
            identity = cls(width=8, use_identity=True)
            torch.manual_seed(42)
            null = cls(width=8, use_identity=False)
            self.assertEqual(identity.state_dict().keys(), null.state_dict().keys())
            for key, value in identity.state_dict().items():
                torch.testing.assert_close(value, null.state_dict()[key], atol=0, rtol=0)

    def test_future_ictal_frames_cannot_change_earlier_participation(self) -> None:
        model = TokenParticipationExpert(width=8).eval()
        changed = self.features.clone()
        changed[:, 7:] = changed[:, 7:] * 100 + 200
        expected = model(self.features, self.calibration)[:, :7]
        actual = model(changed, self.calibration)[:, :7]
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(
            model(self.features[:, :7], self.calibration), expected,
            atol=1e-6, rtol=1e-5,
        )

    def test_models_have_independent_parameters_and_gradients(self) -> None:
        participation = TokenParticipationExpert(width=8)
        onset = TokenOnsetExpert(width=8)
        self.assertTrue(set(map(id, participation.parameters())).isdisjoint(
            set(map(id, onset.parameters()))))
        participation(self.features, self.calibration).square().mean().backward()
        self.assertIsNotNone(participation.encoder.id_frames[0].weight.grad)
        self.assertTrue(all(p.grad is None for p in onset.parameters()))
        onset(self.features, self.calibration).square().mean().backward()
        self.assertIsNotNone(onset.encoder.id_frames[0].weight.grad)

    def test_invalid_calibration_is_rejected(self) -> None:
        model = TokenParticipationExpert(width=8)
        for calibration in (
            self.calibration[:3], self.calibration[:, :1],
            self.calibration[:, :, :16], self.calibration.to(torch.float64),
            self.calibration * float("nan"),
        ):
            with self.assertRaises(ValueError):
                model(self.features, calibration)

    def test_configuration_states_calibration_and_naming_limits(self) -> None:
        model = TokenOnsetExpert(use_identity=False)
        config = model.configuration()
        self.assertFalse(config["use_identity"])
        self.assertFalse(config["use_waveform"])
        self.assertIn("not official SPINT", config["implementation"])
        self.assertIn("no anatomical-position guarantee", config["identity_interpretation"])


if __name__ == "__main__":
    unittest.main()
