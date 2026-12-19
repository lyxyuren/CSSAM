"""Initialization for the trainable CSSAM head; never touches Swin/BERT."""
import torch
from torch import nn


def initialize_cssam_trainable(model, variance_correct=False):
    # ReLU convolutional paths need variance-preserving initialization. Leave
    # attention-specific offsets, residual scales, and pretrained towers intact.
    for module in model.U_net_seg_head.modules():
        if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d)):
            nn.init.kaiming_normal_(module.weight, mode='fan_in', nonlinearity='relu')
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
    head = model.U_net_seg_head
    # Linear/sigmoid outputs should start small, not use the ReLU gain.
    for layer in [head.final_conv, head.mid_hint_conv, head.high_hint_conv]:
        if layer is not None:
            nn.init.normal_(layer.weight, mean=0.0, std=0.01)
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)
    for gate in [head.query_gate_mid, head.query_gate_high]:
        if gate is not None:
            nn.init.xavier_uniform_(gate.hint_proj.weight)
            nn.init.normal_(gate.fuse[-1].weight, mean=0.0, std=0.01)
            nn.init.zeros_(gate.fuse[-1].bias)
    for module in model.neck.modules():
        if isinstance(module, nn.Conv2d):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
    for name in ['text_feat_map', 'text_feat_map_sim']:
        layer = getattr(model.language_model, name)
        nn.init.xavier_uniform_(layer.weight)
        nn.init.zeros_(layer.bias)
    if variance_correct:
        for name, module in model.U_net_seg_head.named_modules():
            if isinstance(module, nn.ConvTranspose2d) or (
                isinstance(module, nn.Conv2d) and (name.endswith('.4') or name in
                ['changechannel1.0', 'changechannel2.0', 'changechannel3.0'])):
                # These linear outputs have no following ReLU: use gain 1.
                nn.init.xavier_uniform_(module.weight)
