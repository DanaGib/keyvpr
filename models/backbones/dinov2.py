import torch
import torch.nn as nn

DINOV2_ARCHS = {
    'dinov2_vits14': 384,
    'dinov2_vitb14': 768,
    'dinov2_vitl14': 1024,
    'dinov2_vitg14': 1536,
}

class DINOv2(nn.Module):
    """
    DINOv2 model

    Args:
        model_name (str): The name of the model architecture 
            should be one of ('dinov2_vits14', 'dinov2_vitb14', 'dinov2_vitl14', 'dinov2_vitg14')
        num_trainable_blocks (int): The number of last blocks in the model that are trainable.
        norm_layer (bool): If True, a normalization layer is applied in the forward pass.
        return_token (bool): If True, the forward pass returns both the feature map and the token.
    """
    def __init__(
            self,
            model_name='dinov2_vitb14',
            num_trainable_blocks=2,
            norm_layer=False,
            return_token=False
        ):
        super().__init__()

        assert model_name in DINOV2_ARCHS.keys(), f'Unknown model name {model_name}'
        self.model = torch.hub.load('facebookresearch/dinov2', model_name)
        self.num_channels = DINOV2_ARCHS[model_name]
        self.num_trainable_blocks = num_trainable_blocks
        self.norm_layer = norm_layer
        self.return_token = return_token


    def forward(self, x):
        """
        The forward method for the DINOv2 class

        Parameters:
            x (torch.Tensor): The input tensor [B, 3, H, W]. H and W should be divisible by 14.

        Returns:
            f (torch.Tensor): The feature map [B, C, H // 14, W // 14].
            t (torch.Tensor): The token [B, C]. This is only returned if return_token is True.
        """

        B, C, H, W = x.shape

        x = self.model.prepare_tokens_with_masks(x)
        
        # First blocks are frozen
        with torch.no_grad():
            for blk in self.model.blocks[:-self.num_trainable_blocks]:
                x = blk(x)
        x = x.detach()

        # Last blocks are trained
        for blk in self.model.blocks[-self.num_trainable_blocks:]:
            x = blk(x)

        if self.norm_layer:
            x = self.model.norm(x)
        
        t = x[:, 0]
        f = x[:, 1:]

        # Reshape to (B, C, H, W)
        f = f.reshape((B, H // 14, W // 14, self.num_channels)).permute(0, 3, 1, 2)

        if self.return_token:
            return f, t
        return f


class FrozenDINOv2(nn.Module):
    """Fully frozen DINOv2 ViT that always returns post-LayerNorm (f, t).

    Unlike ``DINOv2``, every parameter is frozen (patch embed, CLS/pos, all
    transformer blocks, final LayerNorm). Lightning ``train()`` cannot put
    this module back into training mode. Do not use ``num_trainable_blocks=0``
    on ``DINOv2``: Python slicing ``blocks[-0:]`` is the full block list.

    Args:
        model_name: Hub architecture name. Must be a key of ``DINOV2_ARCHS``.
    """

    def __init__(self, model_name: str = "dinov2_vitb14") -> None:
        super().__init__()
        assert model_name in DINOV2_ARCHS, f"Unknown model name {model_name}"
        self.model = torch.hub.load("facebookresearch/dinov2", model_name)
        self.num_channels = DINOV2_ARCHS[model_name]
        for param in self.model.parameters():
            param.requires_grad = False
        self.eval()

    def train(self, mode: bool = True) -> "FrozenDINOv2":
        """Keep the frozen backbone in eval mode regardless of Lightning."""
        return super().train(False)

    def forward(self, x: torch.Tensor):
        """Encode images and return spatial features plus the CLS token.

        Args:
            x: Input images ``[B, 3, H, W]``. ``H`` and ``W`` must be
                divisible by 14.

        Returns:
            f: Spatial patch tokens ``[B, C, H // 14, W // 14]``.
            t: CLS token ``[B, C]``.
        """
        B, _, H, W = x.shape
        if H % 14 != 0 or W % 14 != 0:
            raise AssertionError(
                f"Input size ({H}, {W}) is not divisible by DINO patch size 14"
            )
        with torch.no_grad():
            tokens = self.model.prepare_tokens_with_masks(x)
            for blk in self.model.blocks:
                tokens = blk(tokens)
            tokens = self.model.norm(tokens)
        t = tokens[:, 0]
        f = tokens[:, 1:]
        f = f.reshape(B, H // 14, W // 14, self.num_channels).permute(0, 3, 1, 2)
        return f, t
