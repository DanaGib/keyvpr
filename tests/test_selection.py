"""Model selection for a single evaluation command."""
import pytest

from baselines.registry import BASELINES
from evalkit.selection import MODEL_NAMES, parse_models, require_salad_ckpt


def test_one_model_and_several_models():
    """A command can name one model or several, in the given order."""
    assert parse_models(["selavpr"]) == ["selavpr"]
    chosen = ["selavpr", "cricavpr", "mixvpr_4096"]
    assert parse_models(chosen) == chosen


def test_unknown_or_repeated_model_is_rejected():
    """Names outside the registry, and duplicates, are errors."""
    with pytest.raises(ValueError):
        parse_models(["cosplace"])
    with pytest.raises(ValueError):
        parse_models(["selavpr", "selavpr"])


def test_salad_requires_a_checkpoint():
    """SALAD is loaded from an explicit checkpoint. Other models are not."""
    with pytest.raises(ValueError):
        require_salad_ckpt(["salad", "selavpr"], None)
    require_salad_ckpt(["salad"], "weights/dino_salad.ckpt")
    require_salad_ckpt(["cricavpr", "mixvpr_512"], None)


def test_model_names_match_the_registry():
    """The CLI names and the baseline registry stay the same set."""
    assert set(MODEL_NAMES) == set(BASELINES)
