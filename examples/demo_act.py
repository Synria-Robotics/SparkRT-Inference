"""Run a randomly initialized ACT model without a checkpoint or hardware."""

from _demo import STATE, DemoAgent, run


def build_agent(config, device):
    from sparkmind.learning.IL.models.act_model import ACTModel

    config.robot_state_feature = config.input_features[STATE]
    config.vision_backbone = "resnet18"
    config.pretrained_backbone_weights = None
    config.replace_final_stride_with_dilation = False
    config.use_vae = False
    config.latent_dim = 8
    config.dim_model = 64
    config.dim_feedforward = 128
    config.n_heads = 4
    config.n_encoder_layers = 1
    config.n_decoder_layers = 1
    config.pre_norm = False
    config.dropout = 0.0
    config.feedforward_activation = "relu"
    return DemoAgent(config, ACTModel(config), device)


if __name__ == "__main__":
    run("act", build_agent, chunk_size=100)
