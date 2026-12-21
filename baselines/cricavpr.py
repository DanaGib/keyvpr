"""Loader for the pretrained CricaVPR model.

CricaVPR: Cross-image Correlation-aware Representation Learning for Visual
Place Recognition (CVPR 2024), https://github.com/Lu-Feng/CricaVPR

The hub entry point downloads the authors' checkpoint from their GitHub
release, so no manual asset fetching is needed.
"""
import torch

HUB_REPO = "Lu-Feng/CricaVPR"
HUB_ENTRY = "trained_model"


def load_cricavpr(device: str = "cuda") -> torch.nn.Module:
    """Build CricaVPR with the authors' pretrained weights.

    Args:
        device: Torch device string to move the model to.

    Returns:
        The bare CricaVPRNet in eval mode. forward(images) returns a
        10752-dim L2-normalised global descriptor for images of size 224x224.
    """
    model = torch.hub.load(HUB_REPO, HUB_ENTRY, trust_repo=True)
    # The hub entry wraps the net in DataParallel purely to load its
    # checkpoint. Unwrap it: CricaVPR's cross-image encoder attends across the
    # batch dimension, so letting DataParallel scatter a batch of 16 over 8
    # GPUs would leave each replica correlating only 2 images, silently
    # changing every descriptor.
    if isinstance(model, torch.nn.DataParallel):
        model = model.module
    return model.eval().to(device)
