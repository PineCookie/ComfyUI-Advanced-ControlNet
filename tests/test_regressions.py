import copy
import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

comfyui_path = os.environ.get("COMFYUI_PATH")
if comfyui_path:
    sys.path.insert(0, comfyui_path)

import torch
import comfy.ops

from comfy.controlnet import T2IAdapter

from adv_control.control import T2IAdapterAdvanced
from adv_control.control_anima_vace import ANIMA_VACE_HINTS_KEY, AnimaVACEAdvanced, VACEControlNetAnima
from adv_control.control_lllite import LLLiteModule
from adv_control.control_reference import REF_CONTROL_LIST_ALL, RefConst, refcn_diffusion_model_wrapper_factory


class AnimaVACERegressionTests(unittest.TestCase):
    class Block(torch.nn.Module):
        def forward(self, x, transformer_options):
            return x

    def make_vace(self, **kwargs):
        return VACEControlNetAnima(model_channels=16, num_heads=2, crossattn_emb_channels=16,
                                   operations=comfy.ops.manual_cast, **kwargs)

    def setUp(self):
        vace = self.make_vace()
        self.control = AnimaVACEAdvanced(vace, None, load_device=torch.device("cpu"))
        self.addCleanup(self.control.cleanup)

    def host(self, count):
        dit = SimpleNamespace(blocks=[self.Block() for _ in range(count)],
                              prepare_embedded_sequence=None, t_embedder=None, t_embedding_norm=None,
                              patch_temporal=1, patch_spatial=2)
        return SimpleNamespace(diffusion_model=dit, get_dtype_inference=lambda: torch.bfloat16)

    def test_switch_without_cleanup(self):
        previous = []
        for count, targets in [(40, [0, 10, 20, 31]), (52, [0, 13, 26, 41]), (28, [0, 7, 14, 21])]:
            model = self.host(count)
            self.control.cond_hint = torch.ones(1)
            self.control.pre_run_advanced(model, float)
            self.assertIsNone(self.control.cond_hint)
            self.assertFalse(any(b._forward_hooks for b in previous))
            previous = model.diffusion_model.blocks
            self.assertEqual([i for i, b in enumerate(previous) if b._forward_hooks], targets)
            self.assertEqual(self.control.vace.control_layers, [0, 7, 14, 21])
            self.assertEqual(list(self.control._target_layers.values()), targets)
        with self.assertRaisesRegex(ValueError, "28-block.*36-block"):
            self.control.pre_run_advanced(self.host(36), float)
        self.assertFalse(any(b._forward_hooks for b in previous))

    def test_other_checkpoint_layouts(self):
        self.control.vace = self.make_vace(condition_strategy="first_n")
        self.control.pre_run_advanced(self.host(52), float)
        self.assertEqual(self.control._target_layers, {0: 0, 1: 1, 2: 4, 3: 5})
        self.control.vace = self.make_vace(num_blocks=40, vace_block_every_n=10)
        self.control.pre_run_advanced(self.host(52), float)
        self.assertEqual(self.control._target_layers, {0: 0, 10: 13, 20: 26, 30: 40})

    def test_external_remap_survives_apply_copy(self):
        vace = self.control.vace
        self.assertEqual(vace.control_layers_mapping, {0: 0, 7: 1, 14: 2, 21: 3})
        external = self.control.copy()
        external.vace = copy.copy(vace)
        external.vace.control_layers = [0, 8, 16, 24]
        external.vace.control_layers_mapping = {0: 0, 8: 1, 16: 2, 24: 3}
        applied = external.copy()
        self.addCleanup(applied.cleanup)
        applied.pre_run_advanced(self.host(40), float)
        self.assertEqual(applied._target_layers, {0: 0, 8: 8, 16: 16, 24: 24})
        self.control.pre_run_advanced(self.host(40), float)
        self.assertEqual(self.control._target_layers, {0: 0, 7: 10, 14: 20, 21: 31})

    def test_invalid_external_layers_do_not_install_hooks(self):
        model = self.host(40)
        for layers in ([0, 10, 20, 41], [0, 10, 10, 31], [0, 10, 20], [-1, 10, 20, 31]):
            self.control.vace.control_layers = layers
            with self.assertRaisesRegex(ValueError, "Invalid Anima VACE injection layers"):
                self.control.pre_run_advanced(model, float)
            self.assertFalse(any(b._forward_hooks for b in model.diffusion_model.blocks))

    def test_late_cleanup_preserves_replacement_hook(self):
        model = self.host(40)
        self.control.pre_run_advanced(model, float)
        other = self.control.copy()
        self.addCleanup(other.cleanup)
        self.assertIsNone(other._dit_ref)
        other.pre_run_advanced(model, float)
        self.control.cleanup()
        block = model.diffusion_model.blocks[31]
        self.assertTrue(hasattr(block, "_acn_vace_hook"))
        opts = {ANIMA_VACE_HINTS_KEY: {31: torch.tensor(2.)}}
        self.assertEqual(block(torch.tensor(1.), transformer_options=opts).item(), 3.)
        other.cleanup()
        self.assertFalse(hasattr(block, "_acn_vace_hook"))
        self.assertFalse(block._forward_hooks)


class LLLiteRegressionTests(unittest.TestCase):
    def create_module(self):
        torch.manual_seed(1)
        return LLLiteModule("test", False, 2, 1, 2, 2)

    def create_control(self, effect_mask=None, timestep_mask=None, uncond_multiplier=1.0):
        return SimpleNamespace(
            sub_idxs=None,
            cond_hint=torch.ones((1, 3, 8, 8)),
            latent_dims_div2=None,
            latent_dims_div4=None,
            mask_cond_hint=effect_mask,
            tk_mask_cond_hint=timestep_mask,
            latent_keyframes=None,
            weights=SimpleNamespace(
                has_uncond_multiplier=uncond_multiplier != 1.0,
                uncond_multiplier=uncond_multiplier,
            ),
            batched_number=2,
            cond_or_uncond=[0, 1],
            strength=1.0,
            _current_timestep_keyframe=SimpleNamespace(strength=1.0),
        )

    def test_unconditional_multiplier_uses_sampling_condition_order(self):
        control = self.create_control(uncond_multiplier=0.25)
        output = self.create_module()(torch.ones((2, 1, 2)), control)

        torch.testing.assert_close(output[1], output[0] * 0.25)

    def test_timestep_mask_applies_without_effect_mask(self):
        control = self.create_control(timestep_mask=torch.zeros((1, 8, 8)))
        output = self.create_module()(torch.ones((2, 1, 2)), control)

        torch.testing.assert_close(output, torch.zeros_like(output))

    def test_effect_and_timestep_masks_are_combined(self):
        control = self.create_control(
            effect_mask=torch.ones((1, 8, 8)),
            timestep_mask=torch.zeros((1, 8, 8)),
        )
        output = self.create_module()(torch.ones((2, 1, 2)), control)

        torch.testing.assert_close(output, torch.zeros_like(output))


class T2IAdapterRegressionTests(unittest.TestCase):
    def test_sliding_context_extends_hint_to_full_latent_length(self):
        adapter = object.__new__(T2IAdapterAdvanced)
        adapter.sub_idxs = [2, 3]
        adapter.full_latent_length = 4
        adapter.cond_hint_original = torch.tensor([[[[7.0]]]])
        adapter.cond_hint = None
        adapter.prepare_mask_cond_hint = lambda **kwargs: None

        with patch.object(T2IAdapter, "get_control", lambda self, *args, **kwargs: self.cond_hint_original.clone()):
            output = adapter.get_control_advanced(torch.empty((2, 4, 1, 1)), None, None, 1, {})

        self.assertEqual(output.flatten().tolist(), [7.0, 7.0])
        self.assertEqual(adapter.cond_hint_original.flatten().tolist(), [7.0])


class ReferenceRegressionTests(unittest.TestCase):
    def test_cleanup_does_not_hide_original_exception(self):
        class ReferenceInjections:
            cleaned = False

            def clean_ref_module_mem(self):
                self.cleaned = True

        reference_injections = ReferenceInjections()
        wrapper = refcn_diffusion_model_wrapper_factory(reference_injections)
        transformer_options = {
            REF_CONTROL_LIST_ALL: [SimpleNamespace(should_run=lambda: True)],
            RefConst.REFCN_PRESENT_IN_CONDS: True,
        }

        with self.assertRaisesRegex(KeyError, "cond_or_uncond"):
            wrapper(lambda *args, **kwargs: None, torch.zeros(1), None, None, None, None, transformer_options)

        self.assertTrue(reference_injections.cleaned)


if __name__ == "__main__":
    unittest.main()
