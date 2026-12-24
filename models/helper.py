"""Backbone and SALAD aggregator constructors."""
from models import aggregators
from models import backbones


def get_backbone(backbone_arch: str = "dinov2_vitb14", backbone_config: dict = None):
    """Return a backbone module.

    Args:
        backbone_arch: ``resnet*`` or ``dinov2*``.
        backbone_config: Constructor keyword arguments for that backbone.

    Returns:
        The backbone as an ``nn.Module``.

    Raises:
        ValueError: If the architecture name is unknown.
    """
    cfg = dict(backbone_config or {})
    freeze = bool(cfg.pop("freeze", False))
    if "resnet" in backbone_arch.lower():
        return backbones.ResNet(backbone_arch, **cfg)
    if "dinov2" in backbone_arch.lower():
        if freeze:
            return backbones.FrozenDINOv2(model_name=backbone_arch)
        return backbones.DINOv2(model_name=backbone_arch, **cfg)
    raise ValueError(f"Unsupported backbone: {backbone_arch}")


def get_aggregator(agg_arch: str = "SALAD", agg_config: dict = None):
    """Return a SALAD aggregator.

    Args:
        agg_arch: Must name SALAD.
        agg_config: ``num_channels``, ``num_clusters``, ``cluster_dim``, ``token_dim``.

    Returns:
        The SALAD module.

    Raises:
        ValueError: If ``agg_arch`` is not SALAD.
    """
    if "salad" not in agg_arch.lower():
        raise ValueError(f"Unsupported aggregator: {agg_arch}")
    return aggregators.SALAD(**dict(agg_config or {}))
