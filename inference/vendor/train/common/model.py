"""Qwen3.5 multimodal backbone + shared bilinear decision head, and its builder."""
import math

import torch
from torch import nn



class DecisionHead(nn.Module):
    def __init__(self, hidden_size, projection_dim=256):
        super().__init__()
        self.decision = nn.Linear(hidden_size, projection_dim, bias=False)
        self.candidate = nn.Linear(hidden_size, projection_dim, bias=False)
        self.scale = math.sqrt(projection_dim)

    def forward(self, hidden, positions, decision_position):
        # Compute head and losses in FP32 even with a BF16 backbone.
        d = self.decision(hidden[0, decision_position].float())
        c = self.candidate(hidden[0, positions].float())
        return (c * d).sum(-1) / self.scale


class DecisionModel(nn.Module):
    """One forward pass per branch; logits over candidates, no token generation."""

    def __init__(self, backbone, projection_dim=256):
        super().__init__()
        self.backbone = backbone
        self.head = DecisionHead(backbone.config.text_config.hidden_size, projection_dim)

    def train(self, mode=True):
        super().train(mode)
        if getattr(self, "deterministic", False):
            for module in self.modules():
                if isinstance(module, nn.Dropout):
                    module.eval()
        return self

    def forward(self, question):
        device = next(self.backbone.parameters()).device
        outputs = []
        for branch in question.branches:
            inputs = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in branch.inputs.items()}
            hidden = self.backbone(**inputs, use_cache=False, return_dict=True).last_hidden_state
            outputs.append(self.head(hidden, branch.candidate_positions, branch.decision_position))
        return torch.cat(outputs)


def build_model(config):
    from transformers import AutoModelForImageTextToText
    dtype = {"bf16": torch.bfloat16, "fp32": torch.float32}[config.get("dtype", "bf16")]
    # Load the full published image-text-to-text architecture (Qwen3.5 resolves to
    # Qwen3_5ForConditionalGeneration) before extracting its backbone. Loading the
    # bare inner model can trigger a language-prefix remapping in Transformers 5.4
    # and silently initialize the language tower from scratch.
    container, loading_info = AutoModelForImageTextToText.from_pretrained(
        config["model_path"], dtype=dtype, attn_implementation=config.get("attn_implementation", "sdpa"),
        local_files_only=True, output_loading_info=True)
    if any(loading_info.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise ValueError(f"Incomplete pretrained model load: {loading_info}")
    backbone = container.model
    del container  # Never execute or retain the generation/vocabulary output layer.
    if not all(hasattr(backbone, name) for name in ("language_model", "visual")) \
            or not hasattr(backbone.visual, "merger") or not hasattr(backbone.config, "text_config"):
        raise ValueError(f"{type(backbone).__name__}: expected a Qwen-VL-style backbone with "
                         "language_model, visual.merger and config.text_config")
    backbone.requires_grad_(False)
    from peft import LoraConfig, get_peft_model
    targets = [name for name, module in backbone.language_model.named_modules()
               if isinstance(module, nn.Linear)]
    backbone.language_model = get_peft_model(backbone.language_model, LoraConfig(
        r=config["lora_rank"], lora_alpha=config["lora_alpha"],
        lora_dropout=0.0, target_modules=targets, bias="none"))
    backbone.visual.merger.requires_grad_(True)
    if config["gradient_checkpointing"]:
        backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model = DecisionModel(backbone, config.get("projection_dim", 256))
    model.deterministic = config.get("deterministic", True)
    model.delta_parameter_names = tuple(n for n, p in model.named_parameters() if p.requires_grad)
    model.to(config.get("device", "cuda"))
    return model


def build_compiler(config, media_root="."):
    from transformers import AutoProcessor
    from .compiler import Compiler
    processor = AutoProcessor.from_pretrained(config["model_path"], local_files_only=True)
    return Compiler(processor, media_root, config.get("max_length", 32768), config.get("media_kwargs"))
