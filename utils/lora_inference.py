"""LLaVA-based inference utilities for ITD.

This module wraps the LLaVA model and supports:
- Loading a base LLaVA model + a LoRA adapter.
- Running inference on a list of conversation items (LLaVA format).
- Single-image demo inference.
- Extracting real/tampered scores from generated text.

It intentionally does not import heavy LLaVA modules at the top level so that
other scripts can import it without triggering torch initialization.

For servers with domestic China network access, sets appropriate environment
variables to use hf-mirror.com and local model paths, avoiding network access.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import re
import numpy as np
import torch
from tqdm import tqdm

# Set environment variables for domestic China network access
# This ensures HuggingFace doesn't try to reach the original hf.co endpoints
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_OFFLINE", "0")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "0")



# Cache loaded LLaVA models by (model_path, model_base) so that multiple
# inference calls (e.g. Au then Tp) do not reload the model each time.
_MODEL_CACHE: Dict[Tuple[str, Optional[str]], Tuple[Any, ...]] = {}



def _load_llava_zero_shot(model_path: str):
    """Load a full LLaVA base model directly (no LoRA, no base model merge).

    The LLaVA 1.5 base model config uses model_type="llava", but the LLaVA
    community code registers itself under "llava_llama". We patch the config
    in memory so AutoModel can find LlavaLlamaForCausalLM.
    """
    # Must set offline flags before importing transformers/huggingface_hub.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    from transformers import AutoTokenizer, CLIPVisionModel, CLIPImageProcessor
    from llava.model.language_model.llava_llama import LlavaLlamaForCausalLM, LlavaConfig

    model_path_obj = Path(model_path).resolve()
    print(f"[lora_inference] Loading full LLaVA base model from {model_path_obj}")

    cfg = LlavaConfig.from_pretrained(str(model_path_obj))
    if getattr(cfg, "model_type", None) == "llava":
        cfg.model_type = "llava_llama"
        print("[lora_inference] Patched model_type 'llava' -> 'llava_llama'")

    # Point the vision tower config to the local CLIP directory so the model
    # never tries to reach HuggingFace for it.
    local_clip = model_path_obj.parent / "clip-vit-large-patch14-336"
    if local_clip.exists():
        for attr in ["vision_tower", "mm_vision_tower", "vision_tower_name"]:
            if hasattr(cfg, attr) and getattr(cfg, attr):
                setattr(cfg, attr, str(local_clip))
                print(f"[lora_inference] Patched config.{attr} -> {local_clip}")

    tokenizer = AutoTokenizer.from_pretrained(str(model_path_obj), use_fast=False)
    model = LlavaLlamaForCausalLM.from_pretrained(
        str(model_path_obj),
        config=cfg,
        low_cpu_mem_usage=True,
        torch_dtype=torch.float16,
        device_map="auto",
    )

    vision_tower = model.get_vision_tower()
    # Prefer local CLIP weights if they exist next to the base model
    local_clip = model_path_obj.parent / "clip-vit-large-patch14-336"
    if local_clip.exists():
        vision_tower.vision_tower_name = str(local_clip)
        print(f"[lora_inference] Using local vision tower: {local_clip}")
        # Force-load CLIP from the local directory so the LLaVA tower does not
        # fall back to downloading from HuggingFace.
        if not vision_tower.is_loaded:
            try:
                vision_tower.vision_tower = CLIPVisionModel.from_pretrained(
                    str(local_clip),
                    torch_dtype=torch.float16,
                    low_cpu_mem_usage=True,
                )
                vision_tower.image_processor = CLIPImageProcessor.from_pretrained(str(local_clip))
                vision_tower.is_loaded = True
                print("[lora_inference] Pre-loaded local CLIP tower and image processor")
            except Exception as e:
                print(f"[lora_inference] WARNING: Could not pre-load local CLIP: {e}; falling back to load_model()")
    if not vision_tower.is_loaded:
        vision_tower.load_model()
    vision_tower.to(device="cuda", dtype=torch.float16)

    image_processor = vision_tower.image_processor

    context_len = getattr(model.config, "max_sequence_length", 2048)
    return tokenizer, model, image_processor, context_len


def _load_llava_model(model_path: str, model_base: str):
    """Load LLaVA model with optional LoRA adapter.

    Uses the standard LLaVA loading convention: model_path is the LoRA adapter
    (or full fine-tuned model) and model_base is the base LLaVA model. If
    model_path is a directory containing adapter_config.json, LLaVA will merge
    the adapter into model_base.

    Args:
        model_path: Path to the LoRA adapter (or the full model if no adapter).
        model_base: Path to the base LLaVA model.

    Returns:
        tokenizer, model, image_processor, context_len
    """
    from llava.model.builder import load_pretrained_model
    from llava.mm_utils import get_model_name_from_path

    key = (model_path, model_base)
    if key in _MODEL_CACHE:
        return _MODEL_CACHE[key]

    model_path_obj = Path(model_path).resolve()
    model_base_obj = Path(model_base).resolve() if model_base else None

    # No adapter and no base model means we are loading a full LLaVA model
    # directly. Use our own loader to handle the model_type mismatch.
    if model_base is None or not model_base_obj or not model_base_obj.exists():
        loaded = _load_llava_zero_shot(model_path)
        _MODEL_CACHE[key] = loaded
        return loaded

    # Determine model name for LLaVA's builder. It needs 'llava' to enter the
    # LLaVA-specific branch and 'lora' to enter the LoRA-merging branch. For a
    # LoRA adapter, take the base model name and append '-lora' so both keywords
    # are present (e.g., 'llava-v1.5-7b' -> 'llava-v1.5-7b-lora').
    model_name = get_model_name_from_path(str(model_base_obj))
    if (model_path_obj / "adapter_config.json").exists() and "lora" not in model_name.lower():
        model_name = f"{model_name}-lora"

    # If model_path is an adapter, LLaVA's load_pretrained_model will merge it
    # when model_base is provided. Otherwise it loads model_path directly.
    tokenizer, model, image_processor, context_len = load_pretrained_model(
        model_path=str(model_path_obj),
        model_base=str(model_base_obj) if model_base_obj.exists() else None,
        model_name=model_name,
        load_8bit=False,
        load_4bit=False,
        device_map="auto",
    )

    # Workaround: LLaVA's load_pretrained_model loads non-LoRA weights with
    # load_state_dict on a meta-device model, which is a no-op in newer PyTorch.
    # Re-apply non_lora_trainables.bin with assign=True so projector weights are
    # actually copied into the model. Also handle mm_projector.bin as a fallback.
    _load_additional_projector_weights(model, model_path_obj)

    loaded = (tokenizer, model, image_processor, context_len)
    _MODEL_CACHE[key] = loaded
    return loaded


def _load_additional_projector_weights(model, model_path_obj: Path) -> None:
    """Load projector weights after LLaVA builder to fix meta-device no-op."""
    candidate_files = ["non_lora_trainables.bin", "mm_projector.bin"]
    non_lora_path = None
    for name in candidate_files:
        candidate = model_path_obj / name
        if candidate.exists():
            non_lora_path = candidate
            break

    if non_lora_path is None:
        print(f"[lora_inference] No projector weight file found in {model_path_obj}")
        return

    print(f"[lora_inference] Re-loading projector weights from {non_lora_path.name}")
    non_lora_trainables = torch.load(non_lora_path, map_location="cpu", weights_only=True)
    if not isinstance(non_lora_trainables, dict):
        print(f"[lora_inference] Unexpected projector weight type: {type(non_lora_trainables)}")
        return

    # Normalize keys the same way LLaVA builder does.
    non_lora_trainables = {
        (k[11:] if k.startswith("base_model.") else k): v
        for k, v in non_lora_trainables.items()
    }
    if any(k.startswith("model.model.") for k in non_lora_trainables):
        non_lora_trainables = {
            (k[6:] if k.startswith("model.") else k): v
            for k, v in non_lora_trainables.items()
        }

    # Filter to keys that actually exist in the current model and move them to
    # the parameter's expected device/dtype before assigning.
    state_dict = {}
    model_keys = set(model.state_dict().keys())
    for k, v in non_lora_trainables.items():
        if k not in model_keys:
            continue
        try:
            param = model.get_parameter(k)
            # Move to the device the parameter is supposed to live on (handles
            # accelerate device_map and mixed precision).
            target_device = param.device if param.device.type != "meta" else next(
                p.device for p in model.parameters() if p.device.type != "meta"
            )
            target_dtype = param.dtype if param.dtype != torch.float32 else torch.float16
            if v.device != target_device or v.dtype != target_dtype:
                v = v.to(device=target_device, dtype=target_dtype)
            state_dict[k] = v
        except Exception as e:
            print(f"[lora_inference] Skipping key {k}: {e}")

    if not state_dict:
        print("[lora_inference] No matching projector keys found in model")
        return

    print(f"[lora_inference] Assigning {len(state_dict)} projector keys: {list(state_dict.keys())[:4]}...")
    missing, unexpected = model.load_state_dict(state_dict, strict=False, assign=True)
    if missing:
        print(f"[lora_inference] Missing keys after projector reload: {missing[:8]}")
    if unexpected:
        print(f"[lora_inference] Unexpected keys after projector reload: {unexpected[:8]}")

    # Verify projector is no longer on meta device.
    try:
        meta_keys = [
            name for name, p in model.named_parameters()
            if p.device.type == "meta" and "mm_projector" in name
        ]
        if meta_keys:
            if verbose: print(f"[lora_inference] WARNING: mm_projector still on meta: {meta_keys}")
        else:
            print("[lora_inference] mm_projector weights are assigned to real devices")
    except Exception as e:
        print(f"[lora_inference] Could not verify projector device: {e}")


def _process_images(image_paths: List[str], image_processor, model) -> torch.Tensor:
    """Load and preprocess images for LLaVA."""
    from llava.mm_utils import process_images
    from PIL import Image

    images = []
    for p in image_paths:
        img = Image.open(p).convert("RGB")
        images.append(img)

    image_tensor = process_images(
        images,
        image_processor,
        model.config,
    )
    if isinstance(image_tensor, list):
        image_tensor = [t.to(model.device, dtype=torch.float16) for t in image_tensor]
    else:
        image_tensor = image_tensor.to(model.device, dtype=torch.float16)
    return image_tensor


def _build_conversation(prompts: List[str]) -> List[Dict[str, str]]:
    """Build a LLaVA conversation from a list of prompts."""
    return [{"from": "human", "value": p} for p in prompts]


def _tokenize_conversation(tokenizer, conv, image_tensor, model, max_new_tokens: int = 512):
    """Tokenize a single conversation."""
    from llava.conversation import conv_templates
    from llava.mm_utils import tokenizer_image_token

    conv_template = "vicuna_v1"
    conversation = conv_templates[conv_template].copy()
    for turn in conv:
        if turn["from"] == "human":
            conversation.append_message(conversation.roles[0], turn["value"])
        else:
            conversation.append_message(conversation.roles[1], turn["value"])
    conversation.append_message(conversation.roles[1], None)
    prompt = conversation.get_prompt()

    input_ids = tokenizer_image_token(prompt, tokenizer, return_tensors="pt")
    input_ids = input_ids.unsqueeze(0).to(model.device)
    return input_ids, prompt


def _clamp(x: Optional[float]) -> Optional[float]:
    """Clamp a score to [0, 1] and handle percentages > 1."""
    if x is None:
        return None
    if x > 1.0:
        x = x / 100.0
    return max(0.0, min(1.0, x))


def _extract_scores_from_text(text: str) -> Dict[str, float]:
    """Extract real/tampered scores from generated text.

    First try to parse explicit numerical scores (e.g. "real: 0.1, tampered: 0.9").
    If only one score is found, infer the other as 1 - score. If no labels are
    found but two numbers are present, assume they are (real, tampered) in order.
    Finally, fall back to keyword counting from the main answer.
    """
    if not text:
        return {"real_score": 0.5, "fake_score": 0.5}

    text_lower = text.lower()

    # Patterns for explicit numerical scores. The separator is optional and
    # percentages are tolerated (e.g. "real: 90%").
    real_patterns = [
        r"(?:real|authentic)\s*(?:score|probability|likelihood|confidence|p)?\s*[:=]?\s*([0-9]*\.?[0-9]+)\s*%?",
        r"(?:real|authentic)\s+(?:score|probability|likelihood|confidence)\s+is\s+([0-9]*\.?[0-9]+)\s*%?",
    ]
    fake_patterns = [
        r"(?:tampered|fake|forged|manipulated)\s*(?:score|probability|likelihood|confidence|p)?\s*[:=]?\s*([0-9]*\.?[0-9]+)\s*%?",
        r"(?:tampered|fake|forged|manipulated)\s+(?:score|probability|likelihood|confidence)\s+is\s+([0-9]*\.?[0-9]+)\s*%?",
    ]

    real_score = None
    for pattern in real_patterns:
        m = re.search(pattern, text_lower)
        if m:
            real_score = _clamp(float(m.group(1)))
            break

    fake_score = None
    for pattern in fake_patterns:
        m = re.search(pattern, text_lower)
        if m:
            fake_score = _clamp(float(m.group(1)))
            break

    if real_score is not None and fake_score is not None:
        return {"real_score": real_score, "fake_score": fake_score}
    if real_score is not None:
        return {"real_score": real_score, "fake_score": _clamp(1.0 - real_score)}
    if fake_score is not None:
        return {"real_score": _clamp(1.0 - fake_score), "fake_score": fake_score}

    # Fallback: extract all decimal numbers and assume (real, tampered) order.
    numbers = [float(x) for x in re.findall(r"[0-9]*\.?[0-9]+", text_lower)]
    numbers = [_clamp(x) for x in numbers if _clamp(x) is not None]
    if len(numbers) >= 2:
        return {"real_score": numbers[0], "fake_score": numbers[1]}
    if len(numbers) == 1:
        return {"real_score": _clamp(1.0 - numbers[0]), "fake_score": numbers[0]}

    # Final fallback: keyword counting from the main answer.
    authentic = text_lower.count("authentic") + text_lower.count("real")
    tampered = (
        text_lower.count("tampered")
        + text_lower.count("fake")
        + text_lower.count("forged")
    )
    total = authentic + tampered
    if total == 0:
        return {"real_score": 0.5, "fake_score": 0.5}
    return {
        "real_score": authentic / total,
        "fake_score": tampered / total,
    }


def _extract_text_based_confidence(text: str) -> Dict[str, float]:
    """Extract calibrated real/fake scores from answer semantics.

    This function computes a continuous confidence score based on:
    1. Keyword frequency (how many times authentic/tampered words appear)
    2. Hedging words that reduce confidence
    3. Uncertainty markers that pull scores toward 0.5
    4. Position of the first label word (earlier = more confident)
    """
    if not text:
        return {"real_score": 0.5, "fake_score": 0.5}

    text_lower = text.lower()
    text_len = len(text_lower)

    authentic_words = ["authentic", "genuine", "real", "original", "untampered"]
    tampered_words = ["tampered", "fake", "forged", "manipulated", "altered", "fabricated"]
    hedges = ["likely", "probably", "possibly", "perhaps", "seems", "appears", "may be", "might be", "could be"]
    uncertainty = [
        "not sure", "uncertain", "unclear", "ambiguous", "difficult to tell",
        "hard to tell", "cannot determine", "can't determine", "inconclusive",
    ]
    strong_words = ["definitely", "clearly", "obviously", "certainly", "absolutely", "undoubtedly"]

    def count_words(words):
        return sum(text_lower.count(w) for w in words)

    def first_pos(words):
        min_pos = float('inf')
        for w in words:
            pos = text_lower.find(w)
            if pos >= 0 and pos < min_pos:
                min_pos = pos
        return min_pos if min_pos != float('inf') else None

    auth_count = count_words(authentic_words)
    tamp_count = count_words(tampered_words)
    hedge_count = count_words(hedges)
    uncertain_count = count_words(uncertainty)
    strong_count = count_words(strong_words)

    auth_pos = first_pos(authentic_words)
    tamp_pos = first_pos(tampered_words)

    if auth_count == 0 and tamp_count == 0:
        return {"real_score": 0.5, "fake_score": 0.5}

    total_count = auth_count + tamp_count
    label_ratio = tamp_count / total_count if total_count > 0 else 0.5

    base_confidence = 0.85
    base_confidence += strong_count * 0.05
    base_confidence -= hedge_count * 0.10
    base_confidence -= uncertain_count * 0.15
    base_confidence = max(0.30, min(0.95, base_confidence))

    if auth_pos is not None or tamp_pos is not None:
        if auth_pos is not None and tamp_pos is not None:
            first_label_pos = min(auth_pos, tamp_pos)
        else:
            first_label_pos = auth_pos if auth_pos is not None else tamp_pos
        position_factor = 1.0 - (first_label_pos / text_len)
        base_confidence = base_confidence * (0.7 + 0.3 * position_factor)

    if auth_count > tamp_count:
        fake_score = (1.0 - label_ratio) * base_confidence
    elif tamp_count > auth_count:
        fake_score = label_ratio * base_confidence
    else:
        if auth_pos is not None and tamp_pos is not None:
            if tamp_pos < auth_pos:
                fake_score = base_confidence
            else:
                fake_score = 1.0 - base_confidence
        else:
            fake_score = 0.5

    fake_score = max(0.05, min(0.95, fake_score))
    return {"real_score": _clamp(1.0 - fake_score), "fake_score": _clamp(fake_score)}


def _token_id_for_word(tokenizer, word: str) -> Optional[int]:
    """Get the first token id corresponding to the exact generated verdict word."""

    ids = tokenizer.encode(
        word,
        add_special_tokens=False
    )

    if len(ids) == 0:
        return None

    return ids[0]


def _extract_label_probs_from_logits(
    tokenizer,
    scores: Any,
    output_ids: torch.Tensor,
    input_ids: torch.Tensor,
    label_words: List[str] = ["Authentic", "Tampered"],
    score_temperature: float = 5.0,
    use_entropy_penalty: bool = True,
    verbose: bool = False,
) -> Optional[Dict[str, float]]:
    """Extract calibrated label probabilities from the generation distribution.

    Uses logit difference approach for more calibrated scores:
    - Compute logit difference between tampered and authentic tokens
    - Apply sigmoid with temperature scaling to get smooth probabilities
    - Use entropy penalty to pull uncertain predictions toward 0.5
    """
    if not isinstance(scores, (list, tuple)) or len(scores) == 0:
        return None

    token_ids: List[int] = []
    tid_to_word: Dict[int, str] = {}
    for word in label_words:
        tid = _token_id_for_word(tokenizer, word)
        if tid is None:
            return None
        token_ids.append(tid)
        tid_to_word[tid] = word

    step_idx = 0

    if verbose:
        print(f"[DEBUG] tokenizer info: vocab_size={tokenizer.vocab_size}, pad_token_id={tokenizer.pad_token_id}, eos_token_id={tokenizer.eos_token_id}")
        print(f"[DEBUG] tokenizer for 'authentic': {tokenizer.encode('authentic', add_special_tokens=False)}")
        print(f"[DEBUG] tokenizer for 'tampered': {tokenizer.encode('tampered', add_special_tokens=False)}")
        print(f"[DEBUG] step_idx (position in generated sequence): {step_idx}")
        print(f"[DEBUG] scores length (number of generated steps): {len(scores)}")
        print(f"[DEBUG] generated_seq length: {generated_seq.shape[0]}")
        print(f"[DEBUG] Looking for tokens: {token_ids} in generated_seq")

    logits = scores[step_idx][0]

    if verbose:
        print(f"[DEBUG] logits shape: {logits.shape}")
        print(f"[DEBUG] logits dtype: {logits.dtype}")
        print(f"[DEBUG] logits device: {logits.device}")

    label_logits: List[float] = []
    for word in label_words:
        tid = _token_id_for_word(tokenizer, word)
        if tid is not None and tid < logits.shape[0]:
            label_logits.append(float(logits[tid].item()))
        else:
            label_logits.append(float("-inf"))

    if verbose:
        print(f"[DEBUG] token_ids for labels: {token_ids}")
        print(f"[DEBUG] label_words: {label_words}")
        print(f"[DEBUG] label_logits: {label_logits}")

    authentic_logit = label_logits[label_words.index("Authentic")] if "Authentic" in label_words else label_logits[0]
    tampered_logit = label_logits[label_words.index("Tampered")] if "Tampered" in label_words else label_logits[-1]

    if verbose:
        print(f"[DEBUG] authentic_logit: {authentic_logit}")
        print(f"[DEBUG] tampered_logit: {tampered_logit}")

    logit_diff = tampered_logit - authentic_logit
    fake_score = float(torch.sigmoid(torch.tensor(logit_diff / score_temperature)).item())

    if verbose:
        print(f"[DEBUG] logit_diff: {logit_diff}")
        print(f"[DEBUG] score_temperature: {score_temperature}")
        print(f"[DEBUG] fake_score before clamping: {fake_score}")

    fake_score = max(0.02, min(0.98, fake_score))

    if verbose:
        print(f"[DEBUG] fake_score after clamping: {fake_score}")

    if not use_entropy_penalty:
        return {"authentic": 1.0 - fake_score, "tampered": fake_score}

    full_probs = torch.softmax(logits, dim=-1)
    entropy = -torch.sum(full_probs * torch.log(full_probs + 1e-10)).item()
    max_entropy = np.log(float(full_probs.shape[-1]))
    if max_entropy <= 0:
        return {"authentic": 1.0 - fake_score, "tampered": fake_score}

    uncertainty = float(np.clip(entropy / max_entropy, 0.0, 1.0))
    calibrated_fake = fake_score * (1.0 - uncertainty) + 0.5 * uncertainty
    calibrated_fake = max(0.05, min(0.95, calibrated_fake))

    return {
        "authentic": 1.0 - calibrated_fake,
        "tampered": calibrated_fake,
    }


def _decode_generated(tokenizer, output_ids: torch.Tensor, input_ids: torch.Tensor) -> str:
    """Decode generated tokens, handling LLaVA's generate returning only new tokens.

    LLaVA's generate passes inputs_embeds to super().generate, which may return
    only the generated tokens rather than input_ids + generated tokens. Detect the
    shorter output and decode it directly.
    """
    if output_ids.shape[1] > input_ids.shape[1]:
        generated = output_ids[:, input_ids.shape[1]:]
    else:
        generated = output_ids
    return tokenizer.batch_decode(generated, skip_special_tokens=True)[0]


def _extract_explanation(output_text: str) -> str:
    """Extract explanation after the first verdict label.

    Supports:
    Authentic.
    Authentic:
    Authentic -
    Authentic
    """

    output_text = output_text.strip()

    verdict_pattern = re.compile(
        r"^(Authentic|Tampered)"
        r"(?:[.:,\-\s]+)?"
        r"(.*)$",
        re.IGNORECASE | re.DOTALL,
    )

    match = verdict_pattern.match(output_text)

    if match:
        explanation = match.group(2).strip()
        return explanation

    return output_text


def lora_infer_conversation_items(
    items: List[Dict[str, Any]],
    *,
    model_path: str,
    model_base: str,
    image_root_prefix: Optional[str] = None,
    temperature: float = 0.2,
    top_p: float = 1.0,
    num_beams: int = 1,
    max_new_tokens: int = 512,
    add_scores_turns: bool = True,
    score_mode: str = "auto",
    score_temperature: float = 2.0,
    use_entropy_penalty: bool = True,
    verbose: bool = False,
) -> List[Dict[str, Any]]:
    """Run LLaVA inference on a list of conversation items.

    Args:
        items: List of dicts with keys 'id', 'image', 'conversations'.
        model_path: Path to the LoRA adapter or fine-tuned model.
        model_base: Path to the base LLaVA model.
        image_root_prefix: Optional prefix for relative image paths.
        temperature: Sampling temperature.
        top_p: Nucleus sampling parameter.
        num_beams: Number of beams for generation.
        max_new_tokens: Maximum new tokens to generate.
        add_scores_turns: If True, add a second turn asking for scores.
        score_mode: One of "logits", "text", or "auto". "logits" uses the
            label-token softmax; "text" uses the answer semantics; "auto"
            prefers logits unless the result is extremely polarized, in which
            case it falls back to text-based confidence.
        score_temperature: Temperature applied to the label-token softmax.
            Higher values produce less extreme real/fake scores.
        use_entropy_penalty: If True, dampen scores toward 0.5 when the full
            vocabulary distribution is uncertain (high entropy).

    Returns:
        A copy of items with the model answer added to the conversations.
    """
    tokenizer, model, image_processor, _ = _load_llava_model(model_path, model_base)
    model.eval()

    outputs: List[Dict[str, Any]] = []
    for it in tqdm(items, desc="Infer", disable=False):
        image_path = it.get("image", "")
        if image_path and not os.path.isabs(image_path) and image_root_prefix:
            image_path = os.path.join(image_root_prefix, image_path)
        image_path = os.path.abspath(image_path) if image_path else ""

        conv = it.get("conversations", [])[:]
        # First human turn is the prompt
        if not conv or conv[0].get("from") != "human":
            outputs.append({**it, "answer": "", "error": "Missing human prompt"})
            continue

        prompt = conv[0].get("value", "")

        try:
            image_tensor = _process_images([image_path], image_processor, model) if image_path else None
        except Exception as e:
            outputs.append({**it, "answer": "", "error": f"Image processing failed: {e}"})
            continue

        try:
            input_ids, full_prompt = _tokenize_conversation(tokenizer, _build_conversation([prompt]), image_tensor, model)
            if verbose: print(f"[lora_inference] Prompt (first 200 chars): {full_prompt[:200]!r}")
            if verbose: print(f"[lora_inference] input_ids shape: {input_ids.shape}, device: {input_ids.device}")
            if verbose: print(f"[lora_inference] image_tensor type: {type(image_tensor)}, device: {getattr(image_tensor, 'device', None) if not isinstance(image_tensor, list) else image_tensor[0].device if image_tensor else None}")
            with torch.inference_mode():
                generation_output = model.generate(
                    input_ids,
                    images=image_tensor,
                    do_sample=True if temperature > 0 else False,
                    temperature=0,
                    top_p=top_p,
                    num_beams=num_beams,
                    max_new_tokens=max_new_tokens,
                    use_cache=True,
                    return_dict_in_generate=True,
                    output_scores=True,
                )
            output_ids = generation_output.sequences
            scores = generation_output.scores
            if verbose: print(f"[lora_inference] output_ids shape: {output_ids.shape}")
            if verbose: print(f"[lora_inference] output_ids raw: {output_ids.tolist()}")
            if verbose: print(f"[lora_inference] output_ids direct decode: {tokenizer.batch_decode(output_ids, skip_special_tokens=True)[0]!r}")
            output_text = _decode_generated(tokenizer, output_ids, input_ids)
            if verbose: print(f"[lora_inference] output_text before strip: {output_text!r}")
            output_text = output_text.strip()

            # Select scoring strategy.
            # "logits": label-token softmax (with optional calibration).
            # "text": semantic confidence derived from the generated answer.
            # "auto": use logits unless it is extremely polarized (<0.05 or >0.95),
            #         in which case fall back to text-based confidence.
            if score_mode == "text":
                scores = _extract_text_based_confidence(output_text)
                if verbose:
                    print(f"[lora_inference] text-based confidence scores: {scores}")
            else:
                label_probs = _extract_label_probs_from_logits(
                    tokenizer,
                    scores,
                    output_ids,
                    input_ids,
                    score_temperature=score_temperature,
                    use_entropy_penalty=use_entropy_penalty,
                    verbose=verbose,
                )
                if label_probs is not None and all(np.isfinite(v) for v in label_probs.values()):
                    scores = {
                        "real_score": label_probs.get("authentic", 0.5),
                        "fake_score": label_probs.get("tampered", 0.5),
                    }
                    if verbose:
                        print(f"[lora_inference] logit-based scores: {scores}")
                        text_lower = output_text.lower()
                        if "authentic" in text_lower and scores["fake_score"] > 0.5:
                            print(f"[lora_inference] WARNING: text says authentic but fake_score > 0.5")
                        elif "tampered" in text_lower and scores["fake_score"] < 0.5:
                            print(f"[lora_inference] WARNING: text says tampered but fake_score < 0.5")
                else:
                    scores = _extract_scores_from_text(output_text)
                    if verbose: print(f"[lora_inference] text-based scores: {scores}")

            explanation = _extract_explanation(output_text)
            new_item = {
                **it,
                "answer": output_text,
                "explanation": explanation,
                "real_score": scores.get("real_score", 0.5),
                "fake_score": scores.get("fake_score", 0.5),
            }
            # Append assistant answer to conversations for record
            if len(conv) > 1 and conv[1].get("from") == "gpt":
                conv[1]["value"] = output_text
            else:
                conv.insert(1, {"from": "gpt", "value": output_text})
            new_item["conversations"] = conv
            outputs.append(new_item)
        except Exception as e:
            outputs.append({**it, "answer": "", "error": f"Generation failed: {e}"})

    return outputs


def single_image_infer_with_scores(
    image_path: str,
    question: str,
    model_path: str,
    model_base: str,
    temperature: float = 0.0,
    top_p: float = 1.0,
    num_beams: int = 1,
    max_new_tokens: int = 512,
    score_mode: str = "auto",
    score_temperature: float = 2.0,
    use_entropy_penalty: bool = True,
    verbose: bool = False,
) -> Dict[str, Any]:
    """Run inference on a single image for the demo script.

    Returns a dict with keys: answer, real_score, fake_score.
    """
    item = {
        "id": "0",
        "image": image_path,
        "conversations": [{"from": "human", "value": question}],
    }
    answered = lora_infer_conversation_items(
        [item],
        model_path=model_path,
        model_base=model_base,
        temperature=temperature,
        top_p=top_p,
        num_beams=num_beams,
        max_new_tokens=max_new_tokens,
        add_scores_turns=False,
        score_mode=score_mode,
        score_temperature=score_temperature,
        use_entropy_penalty=use_entropy_penalty,
        verbose=verbose,
    )
    return answered[0] if answered else {"answer": "", "real_score": 0.5, "fake_score": 0.5}


def infer_batch_with_scores(
    items: List[Dict[str, Any]],
    *,
    model_path: str,
    model_base: str,
    temperature: float = 0.2,
    top_p: float = 1.0,
    num_beams: int = 1,
    max_new_tokens: int = 512,
    score_mode: str = "auto",
    score_temperature: float = 2.0,
    use_entropy_penalty: bool = True,
    verbose: bool = False,
) -> List[Dict[str, Any]]:
    """Convenience wrapper for batch inference used by eval/infer/runner.py."""
    return lora_infer_conversation_items(
        items,
        model_path=model_path,
        model_base=model_base,
        temperature=temperature,
        top_p=top_p,
        num_beams=num_beams,
        max_new_tokens=max_new_tokens,
        add_scores_turns=False,
        score_mode=score_mode,
        score_temperature=score_temperature,
        use_entropy_penalty=use_entropy_penalty,
        verbose=verbose,
    )
