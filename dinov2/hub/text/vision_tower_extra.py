from typing import Tuple
import torch
from torch import Tensor
from .vision_tower import VisionTower


class ExtraVisionTower(VisionTower):
    """
    Same as VisionTower but threads extra tokens through the head
    (kept separate from class/register/patch tokens).
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.num_extra_tokens = getattr(self.backbone, "num_extra_tokens", 0)

    def get_backbone_features(self, images: Tensor):
        tokens = self.backbone.get_intermediate_layers(
            images,
            n=self.patch_token_layer,
            return_class_token=True,
            return_register_tokens=True,
            return_extra_tokens=True,
        )
        # Follow original logic: last layer for class token, first for others.
        class_token = tokens[-1][1]
        patch_tokens = tokens[0][0]
        register_tokens = tokens[0][2]
        extra_tokens = tokens[0][3]
        return class_token, patch_tokens, register_tokens, extra_tokens

    def get_class_and_patch_tokens(self, images: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        class_token, patch_tokens, register_tokens, extra_tokens = self.get_backbone_features(images)
        # Concatenate all tokens for the head: [CLS, registers, extras, patches]
        image_tokens = self.head(
            torch.cat([class_token.unsqueeze(1), register_tokens, extra_tokens, patch_tokens], dim=1)
        )
        # Recover class, extra, and patch tokens after head
        cls = image_tokens[:, 0]
        start_regs = 1
        start_extra = start_regs + self.num_register_tokens
        end_extra = start_extra + self.num_extra_tokens
        extra_after_head = image_tokens[:, start_extra:end_extra]
        patch_after_head = image_tokens[:, end_extra:]
        return cls, patch_after_head, extra_after_head

    def forward(self, images: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        cls, patch_tokens, extra_tokens = self.get_class_and_patch_tokens(images)
        return cls, patch_tokens, extra_tokens