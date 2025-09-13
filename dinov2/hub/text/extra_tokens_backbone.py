import torch
import torch.nn as nn
from typing import Sequence, Union
from dinov2.models.vision_transformer import DinoVisionTransformer


class ExtraTokenBackbone(nn.Module):
    """
    Wraps a DinoVisionTransformer to inject trainable extra tokens that:
    - are distinct from class/register/patch tokens
    - pass through the full transformer stack
    - are not loaded from the pretrained state dict (freshly initialized)
    - keep the original backbone frozen
    """
    def __init__(self, base: DinoVisionTransformer, num_extra_tokens: int = 1):
        super().__init__()
        self.base = base
        self.embed_dim = base.embed_dim
        self.num_heads = base.num_heads
        self.patch_size = base.patch_size
        self.num_register_tokens = getattr(base, "num_register_tokens", 0)
        self.num_extra_tokens = int(num_extra_tokens)

        self.extra_tokens = (  # add extra tokens
            nn.Parameter(torch.zeros(1, self.num_extra_tokens, self.embed_dim))
            if self.num_extra_tokens > 0
            else None
        )

        if self.extra_tokens is not None:  # init extra tokens
            nn.init.normal_(self.extra_tokens, std=1e-6)

        # Freeze all original backbone params; only extra_tokens (and later the head) will train.
        for p in self.base.parameters():
            p.requires_grad = False

    def init_weights(self):
        # Only initialize our added parameters. Do NOT touch base weights.
        if self.extra_tokens is not None:
            nn.init.normal_(self.extra_tokens, std=1e-6)

    @torch.no_grad()
    def _split_tokens(self, x: torch.Tensor):
        cls = x[:, :1]
        regs = x[:, 1 : 1 + self.num_register_tokens] if self.num_register_tokens else x[:, 1:1]
        start_extra = 1 + self.num_register_tokens
        num_extra = (self.num_extra_tokens or 0)
        extras = x[:, start_extra : start_extra + num_extra] if num_extra else x[:, start_extra:start_extra]
        patches = x[:, start_extra + num_extra :]
        return cls, regs, extras, patches

    def prepare_tokens_with_masks(self, x, masks=None):
        # Use base logic to build [CLS (+pos) + (registers) + patches (+pos for cls+patch only)].
        x = self.base.prepare_tokens_with_masks(x, masks)
        # Insert our extra tokens right after registers, before patches (no pos-embed, like registers).
        if self.extra_tokens is not None:
            B = x.size(0)
            cls, regs, _, patches = self._split_tokens(x)
            x = torch.cat(
                [cls, regs, self.extra_tokens.to(x.dtype).expand(B, -1, -1), patches],
                dim=1,
            )
        return x

    def forward_features(self, x, masks=None):
        if isinstance(x, list): # for list of images
            raise NotImplementedError("list input not supported in ExtraTokenBackbone")
        x = self.prepare_tokens_with_masks(x, masks) # make x sequence of tokens

        for blk in self.base.blocks: # pass through transformer blocks
            x = blk(x)
        x_norm = self.base.norm(x)
        # return dict?
        return x_norm

    def get_intermediate_layers(
        self,
        x: torch.Tensor,
        n: Union[int, Sequence] = 1,
        reshape: bool = False,
        return_class_token: bool = False,
        return_register_tokens: bool = False,
        return_extra_tokens: bool = False,
        norm: bool = True,
    ):
        x = self.prepare_tokens_with_masks(x)
        outputs = []
        blocks = self.base.blocks
        blocks_to_take = range(len(blocks) - n, len(blocks)) if isinstance(n, int) else n
        for i, blk in enumerate(blocks):
            x = blk(x)
            if i in blocks_to_take:
                outputs.append(x)
        assert len(outputs) == len(blocks_to_take), f"only {len(outputs)} / {len(blocks_to_take)} blocks found"

        if norm:
            outputs = [self.base.norm(out) for out in outputs]

        tuples = []
        for out in outputs:
            cls = out[:, :1]
            regs = out[:, 1 : 1 + self.num_register_tokens] if self.num_register_tokens else out[:, 1:1]
            start_extra = 1 + self.num_register_tokens
            num_extra = (self.num_extra_tokens or 0)
            extras = out[:, start_extra : start_extra + num_extra] if num_extra else out[:, start_extra:start_extra]
            patches = out[:, start_extra + num_extra :]
            tuples.append((patches, cls, regs, extras))

        if reshape:
            B, _, w, h = x.shape
            tuples = [
                (
                    patches.reshape(B, w // self.patch_size, h // self.patch_size, -1).permute(0, 3, 1, 2).contiguous(),
                    cls,
                    regs,
                    extras,
                )
                for (patches, cls, regs, extras) in tuples
            ]

        if return_class_token or return_register_tokens or return_extra_tokens:
            # Return tuple per layer: (patches, class, registers, extras)
            return tuple(tuples)
        else:
            # Default parity with base API: only patches
            return tuple(t[0] for t in tuples)