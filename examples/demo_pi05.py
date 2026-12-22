"""Run the Pi0.5 inference path with tiny random networks and local byte tokens."""

from _demo import DIM, SIZE, STATE, DemoAgent, run

import torch
from torch import nn
from transformers import GemmaConfig, PaliGemmaConfig
from sparkmind.learning.VLA.models.pi05_model import (
    PI05Pytorch,
    PaliGemmaForConditionalGenerationWithPiGemma,
    PaliGemmaWithExpertModel,
    PiGemmaForCausalLM,
)
from sparkrt.io.checkpoint import _sparkmind_pi05_agent_class

WIDTH = 64
VOCAB = 260  # 0..2 reserved, 3..258 for bytes, 259 for the image token.


class TinyVisionLanguageExpert(PaliGemmaWithExpertModel):
    """Keep the PiGemma forward path without allocating the full-size networks."""

    def __init__(self):
        # The upstream constructor fixes the vocabulary and vision tower sizes.
        nn.Module.__init__(self)
        self.freeze_vision_encoder = self.train_expert_only = False
        self.attention_backend = "eager"
        text = dict(
            hidden_size=WIDTH, intermediate_size=128, num_hidden_layers=2,
            num_attention_heads=4, num_key_value_heads=1, head_dim=16, vocab_size=VOCAB,
        )
        vlm = PaliGemmaConfig(
            text_config=GemmaConfig(**text),
            vision_config=dict(
                image_size=SIZE, patch_size=16, hidden_size=WIDTH,
                intermediate_size=128, num_hidden_layers=1, num_attention_heads=4,
            ),
            projection_dim=WIDTH, hidden_size=WIDTH, vocab_size=VOCAB,
            image_token_index=VOCAB - 1,
        )
        self.paligemma = PaliGemmaForConditionalGenerationWithPiGemma(vlm)
        expert = GemmaConfig(**text, use_adarms=True, adarms_cond_dim=WIDTH)
        self.gemma_expert = PiGemmaForCausalLM(expert)
        self.gemma_expert.model.embed_tokens = None


class TinyPi05(PI05Pytorch):
    """Only change initialization. SparkRT runs prefix encoding and denoising."""

    def __init__(self, config):
        nn.Module.__init__(self)
        self.config = config
        self.gradient_checkpointing_enabled = False
        self.rtc_processor = None
        self.paligemma_with_expert = TinyVisionLanguageExpert()
        self.action_in_proj = nn.Linear(config.max_action_dim, WIDTH)
        self.action_out_proj = nn.Linear(WIDTH, config.max_action_dim)
        self.time_mlp_in = nn.Linear(WIDTH, WIDTH)
        self.time_mlp_out = nn.Linear(WIDTH, WIDTH)


class Pi05DemoAgent(DemoAgent):
    prepare_images = _sparkmind_pi05_agent_class().prepare_images

    def _get_language_inputs(self, batch, batch_size, device):
        # Encode task bytes and quantized state locally, without a tokenizer file.
        task = batch["task"].encode("utf-8")[:96]
        ids = torch.tensor([b + 3 for b in task], device=device)
        state = ((batch[STATE] + 1) * 128).long().clamp(0, 255) + 3
        tokens = torch.cat((ids.expand(batch_size, -1), state), dim=1)
        return tokens, torch.ones_like(tokens, dtype=torch.bool)


def build_agent(config, device):
    config.image_resolution = (SIZE, SIZE)
    config.max_action_dim = DIM
    config.num_inference_steps = 3
    config.min_period = 0.004
    config.max_period = 4.0
    config.rtc_config = None
    return Pi05DemoAgent(config, TinyPi05(config), device)


if __name__ == "__main__":
    run("pi05", build_agent, chunk_size=50, instruction="Pick up the orange block")
