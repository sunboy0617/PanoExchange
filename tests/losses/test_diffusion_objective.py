"""Regression coverage for diffusion-only loss and historical adapter loading."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn
from safetensors.torch import save_file

from panoexchange.stage2.exchange.model import LoRALinear
from panoexchange.stage2.exchange.pipeline import training_loss
from panoexchange.stage2.exchange.runtime import adapter_parameter_names, load_adapter, save_adapter


class TinyAdapterModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = {"exchange_type": "pointcloud_local_v2", "lora_rank": 2, "lora_alpha": 2}
        self.pov = nn.Module()
        self.pov.dim = 4
        self.pov.proj = LoRALinear(nn.Linear(4, 4), 2, 2)
        self.exchange = nn.ModuleDict({"0": nn.Linear(4, 4, bias=False)})


class DiffusionLossTests(unittest.TestCase):
    def test_objective_and_gradient_match_weighted_future_frame_mse(self):
        class Predictor(nn.Module):
            def __init__(self):
                super().__init__()
                self.scale = nn.Parameter(torch.tensor(0.3))

            def forward(self, noisy, t, context, cameras, geometry, *, return_diagnostics):
                assert return_diagnostics
                self.predictions = {k: self.scale * x for k, x in noisy.items()}
                return self.predictions, {}

        shape = (2, 1, 3, 1, 1)
        streams = ('a', 'b', 'pano')
        targets = {k: torch.full(shape, float(i + 1)) for i, k in enumerate(streams)}
        noises = {k: torch.full(shape, float(i) - 0.5) for i, k in enumerate(streams)}
        contexts = {k: torch.zeros(2, 1, 2) for k in streams}
        batch = {'target': targets, 'initial': {k: v[:, :, :1] for k, v in targets.items()},
                 'context': contexts, 'negative_context': contexts, 'cameras': {}, 'pointcloud_geometry': {}}
        schedule = SimpleNamespace(training=True, timesteps=torch.tensor([200., 800.]),
                                   sigmas=torch.tensor([0.2, 0.8]), linear_timesteps_weights=torch.tensor([2., 3.]))
        model = Predictor()
        with patch('torch.randint', return_value=torch.tensor([0, 1])), \
             patch('torch.randn_like', side_effect=[noises[k] for k in streams]):
            actual, metrics = training_loss(model, batch, schedule, pano_weight=0.25, text_dropout=0.)
        per_stream = {k: (model.predictions[k][:, :, 1:] - (noises[k] - targets[k])[:, :, 1:]).square().flatten(1).mean(1)
                      for k in streams}
        expected = (((per_stream['a'] + per_stream['b']) / 2 + 0.25 * per_stream['pano']) * torch.tensor([2., 3.])).mean()
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(torch.autograd.grad(actual, model.scale, retain_graph=True)[0],
                                   torch.autograd.grad(expected, model.scale)[0])
        self.assertFalse(any(k.startswith('corr/') for k in metrics))

    def test_non_training_scheduler_rejected(self):
        with self.assertRaisesRegex(ValueError, 'training=True'):
            training_loss(None, {'context': torch.zeros(1, 1, 1)}, SimpleNamespace(training=False))


class AdapterCompatibilityTests(unittest.TestCase):
    def load_case(self, *, historical=False, mutation=None):
        model = TinyAdapterModel()
        parameters = dict(model.named_parameters())
        state = {n: torch.full_like(parameters[n], 0.125) for n in adapter_parameter_names(model)}
        config = dict(model.config)
        if historical:
            config.update(corr_loss_weight=0.01, corr_proj_dim=3)
            for site in ('exchange', 'final'):
                for view in ('pers', 'pano'):
                    state[f'correspondence.{site}.{view}_projection.weight'] = torch.ones(3, 4)
        if mutation:
            mutation(state)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / 'metadata.json').write_text(json.dumps({'step': 7, 'config': config}))
            save_file(state, str(path / 'adapters.safetensors'))
            if historical and mutation is None:
                with self.assertWarnsRegex(UserWarning, 'four validated'):
                    report = load_adapter(model, path)
            else:
                report = load_adapter(model, path)
        for name in adapter_parameter_names(model):
            torch.testing.assert_close(parameters[name], torch.full_like(parameters[name], 0.125))
        return report

    def test_new_checkpoint_save_load_omits_legacy_loss_settings(self):
        model = TinyAdapterModel()
        old_config = dict(model.config, corr_loss_weight=0.01, corr_proj_dim=3)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'checkpoint'
            with patch('panoexchange.stage2.exchange.runtime.owned_path', side_effect=Path):
                save_adapter(model, path, old_config, 8)
            metadata = json.loads((path / 'metadata.json').read_text())
            self.assertFalse(any(k.startswith('corr_') for k in metadata['config']))
            restored = TinyAdapterModel()
            report = load_adapter(restored, path)
        self.assertEqual(report['ignored_legacy_auxiliary_tensors'], [])
        for name in adapter_parameter_names(model):
            torch.testing.assert_close(dict(model.named_parameters())[name],
                                       dict(restored.named_parameters())[name])
        self.assertEqual(old_config['corr_loss_weight'], 0.01)

    def test_clean_checkpoint(self):
        self.assertEqual(self.load_case()['ignored_legacy_auxiliary_tensors'], [])

    def test_historical_checkpoint(self):
        report = self.load_case(historical=True)
        self.assertEqual(len(report['ignored_legacy_auxiliary_tensors']), 4)

    def test_missing_generation_weight_rejected(self):
        with self.assertRaisesRegex(ValueError, 'architecture mismatch'):
            self.load_case(mutation=lambda s: s.pop('exchange.0.weight'))

    def test_unexpected_generation_weight_rejected(self):
        with self.assertRaisesRegex(ValueError, 'architecture mismatch'):
            self.load_case(mutation=lambda s: s.update({'unexpected.weight': torch.ones(1)}))

    def test_generation_shape_mismatch_rejected(self):
        with self.assertRaisesRegex(ValueError, 'Adapter shape mismatch'):
            self.load_case(mutation=lambda s: s.update({'exchange.0.weight': torch.ones(1)}))

    def test_partial_historical_heads_rejected(self):
        with self.assertRaisesRegex(ValueError, 'auxiliary-head checkpoint mismatch'):
            self.load_case(historical=True, mutation=lambda s: s.pop('correspondence.final.pers_projection.weight'))

    def test_historical_head_shape_mismatch_rejected(self):
        with self.assertRaisesRegex(ValueError, 'auxiliary-head shape mismatch'):
            self.load_case(historical=True, mutation=lambda s: s.update({'correspondence.final.pers_projection.weight': torch.ones(2, 4)}))

    def test_undeclared_auxiliary_head_rejected(self):
        with self.assertRaisesRegex(ValueError, 'auxiliary-head checkpoint mismatch'):
            self.load_case(mutation=lambda s: s.update({'correspondence.final.pers_projection.weight': torch.ones(3, 4)}))


if __name__ == '__main__':
    unittest.main()
