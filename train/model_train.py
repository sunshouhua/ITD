"""Thin wrapper around LLaVA training script."""

from __future__ import annotations


def _patch_transformers_from_pretrained() -> None:
    """Patch transformers' from_pretrained base method to ignore attn_implementation."""
    import transformers.modeling_utils as modeling_utils
    
    _original_func = modeling_utils.PreTrainedModel.from_pretrained.__func__
    
    @classmethod
    def _patched_from_pretrained(cls, pretrained_model_name_or_path, *args, **kwargs):
        kwargs.pop("attn_implementation", None)
        return _original_func(cls, pretrained_model_name_or_path, *args, **kwargs)
    
    modeling_utils.PreTrainedModel.from_pretrained = _patched_from_pretrained


def main() -> None:
    _patch_transformers_from_pretrained()
    
    from llava.train.train import train
    train()


if __name__ == "__main__":
    main()