import torch
import math

from .backbones import dinov2_vitl14_reg
from .utils import _DINOV2_BASE_URL


def dinov2_vitl14_reg4_dinotxt_tet1280d20h24l():
    from .text.dinotxt_model import DinoTxtConfig, DinoTxt
    from .text.dinov2_wrapper import DINOv2Wrapper
    from .text.text_transformer import TextTransformer

    dinotxt_config = DinoTxtConfig(
        embed_dim=2048,
        vision_model_freeze_backbone=True,
        vision_model_train_img_size=224,
        vision_model_use_class_token=True,
        vision_model_use_patch_tokens=True,
        vision_model_num_head_blocks=2,
        vision_model_head_blocks_drop_path=0.3,
        vision_model_use_linear_projection=False,
        vision_model_patch_tokens_pooler_type="mean",
        vision_model_patch_token_layer=1,  # which layer to take patch tokens from
        # 1 - last layer, 2 - second last layer, etc.
        text_model_freeze_backbone=False,
        text_model_num_head_blocks=0,
        text_model_head_blocks_is_causal=False,
        text_model_head_blocks_drop_prob=0.0,
        text_model_tokens_pooler_type="argmax",
        text_model_use_linear_projection=True,
        init_logit_scale=math.log(1 / 0.07),
        init_logit_bias=None,
        freeze_logit_scale=False,
    )
    vision_backbone = DINOv2Wrapper(dinov2_vitl14_reg())
    text_backbone = TextTransformer(
        context_length=77,
        vocab_size=49408,
        dim=1280,
        num_heads=20,
        num_layers=24,
        ffn_ratio=4,
        is_causal=True,
        ls_init_value=None,
        dropout_prob=0.0,
    )
    model = DinoTxt(dinotxt_config, vision_backbone, text_backbone)
    model.init_weights()
    model.visual_model.backbone = vision_backbone
    model.eval()

    visual_model_head_state_dict = torch.hub.load_state_dict_from_url(
        _DINOV2_BASE_URL + "/dinov2_vitl14/dinov2_vitl14_reg4_dinotxt_tet1280d20h24l_vision_head.pth",
        map_location="cpu",
    )
    text_model_state_dict = torch.hub.load_state_dict_from_url(
        _DINOV2_BASE_URL + "/dinov2_vitl14/dinov2_vitl14_reg4_dinotxt_tet1280d20h24l_text_encoder.pth",
        map_location="cpu",
    )
    model.visual_model.head.load_state_dict(visual_model_head_state_dict, strict=True)
    model.text_model.load_state_dict(text_model_state_dict, strict=True)
    return model


def dinov2_vitl14_reg4_dinotxt_tet1280d20h24l_extra_tokens(num_extra_tokens: int = 8):
    """
    Variant that keeps the original ViT-L backbone frozen and adds trainable extra tokens
    that pass through the full ViT and Vision head. Extra tokens are freshly initialized
    (not loaded from any .pth).
    """
    from .text.dinotxt_model import DinoTxtConfig, DinoTxt
    from .text.text_transformer import TextTransformer
    from .text.vision_tower_extra import ExtraVisionTower
    from .text.extra_tokens_backbone import ExtraTokenBackbone
    from .backbones import dinov2_vitl14_reg

    dinotxt_config = DinoTxtConfig(
        embed_dim=2048,
        vision_model_freeze_backbone=True,  # freeze original ViT params
        vision_model_train_img_size=224,
        vision_model_use_class_token=True,
        vision_model_use_patch_tokens=True,
        vision_model_num_head_blocks=2,
        vision_model_head_blocks_drop_path=0.3,
        vision_model_use_linear_projection=False,
        vision_model_patch_tokens_pooler_type="mean",
        vision_model_patch_token_layer=1,
        text_model_freeze_backbone=False,
        text_model_num_head_blocks=0,
        text_model_head_blocks_is_causal=False,
        text_model_head_blocks_drop_prob=0.0,
        text_model_tokens_pooler_type="argmax",
        text_model_use_linear_projection=True,
        init_logit_scale=math.log(1 / 0.07),
        init_logit_bias=None,
        freeze_logit_scale=False,
    )

    # Base pretrained ViT-L (frozen)
    base_vit = dinov2_vitl14_reg()
    vision_backbone = ExtraTokenBackbone(base_vit, num_extra_tokens=num_extra_tokens)

    # Vision tower that includes extra tokens
    vision_tower = ExtraVisionTower(
        backbone=vision_backbone,
        freeze_backbone=dinotxt_config.vision_model_freeze_backbone,
        embed_dim=dinotxt_config.embed_dim,
        num_head_blocks=dinotxt_config.vision_model_num_head_blocks,
        head_blocks_block_drop_path=dinotxt_config.vision_model_head_blocks_drop_path,
        use_class_token=dinotxt_config.vision_model_use_class_token,
        use_patch_tokens=dinotxt_config.vision_model_use_patch_tokens,
        patch_token_layer=dinotxt_config.vision_model_patch_token_layer,
        patch_tokens_pooler_type=dinotxt_config.vision_model_patch_tokens_pooler_type,
        use_linear_projection=dinotxt_config.vision_model_use_linear_projection,
    )

    # Text transformer (same as original)
    text_backbone = TextTransformer(
        context_length=77,
        vocab_size=49408,
        dim=1280,
        num_heads=20,
        num_layers=24,
        ffn_ratio=4,
        is_causal=True,
        ls_init_value=None,
        dropout_prob=0.0,
    )

    model = DinoTxt(dinotxt_config, vision_backbone, text_backbone)
    model.init_weights()

    # Swap in the extra-token-aware tower before loading weights
    model.visual_model = vision_tower

    model.eval()

    # Load heads as usual (visual head + text encoder). Extra tokens are new; nothing to load for them.
    visual_model_head_state_dict = torch.hub.load_state_dict_from_url(
        _DINOV2_BASE_URL + "/dinov2_vitl14/dinov2_vitl14_reg4_dinotxt_tet1280d20h24l_vision_head.pth",
        map_location="cpu",
    )
    text_model_state_dict = torch.hub.load_state_dict_from_url(
        _DINOV2_BASE_URL + "/dinov2_vitl14/dinov2_vitl14_reg4_dinotxt_tet1280d20h24l_text_encoder.pth",
        map_location="cpu",
    )
    model.visual_model.head.load_state_dict(visual_model_head_state_dict, strict=True)
    model.text_model.load_state_dict(text_model_state_dict, strict=True)
    return model


def get_tokenizer():
    from .text.tokenizer import Tokenizer
    import requests
    from io import BytesIO

    url = _DINOV2_BASE_URL + "/thirdparty/bpe_simple_vocab_16e6.txt.gz"
    try:
        response = requests.get(url)
        response.raise_for_status()
        file_buf = BytesIO(response.content)
        return Tokenizer(vocab_path=file_buf)
    except Exception as e:
        raise FileNotFoundError(f"Failed to download file from url {url} with error last: {e}")
