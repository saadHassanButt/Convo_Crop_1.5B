"""
paligemma_zero_shot_analysis_fixed.py
=====================================

Zero-shot caption/description generation + evaluation for PaliGemma.

- Loads google/paligemma-3b-mix-224
- Runs multiple prompts
- Decodes only the newly generated tokens (like your FastVLM script)
- Cleans common artifacts
- Computes BLEU / ROUGE / TF-IDF cosine similarity
- Picks the best prompt by a quick score (avg ROUGE-1 and ROUGE-L)
"""

import re
import torch
from PIL import Image

from transformers import AutoProcessor, PaliGemmaForConditionalGeneration
from rouge_score import rouge_scorer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import sacrebleu


# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------
MODEL_ID = "google/paligemma-3b-pt-224"
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
DTYPE = torch.bfloat16 if torch.cuda.is_available() else torch.float32


# -----------------------------------------------------------------------------
# Load model + processor
# -----------------------------------------------------------------------------
def load_model_and_processor(model_id: str, device: str, dtype: torch.dtype):
    processor = AutoProcessor.from_pretrained(model_id)

    # device_map can be "auto" or explicit device string. For single GPU:
    model = PaliGemmaForConditionalGeneration.from_pretrained(
        model_id,
        torch_dtype=dtype,
        device_map="auto" if device != "cpu" else None,
        revision="bfloat16" if dtype == torch.bfloat16 else None,
    ).eval()

    return processor, model


# -----------------------------------------------------------------------------
# Cleaning + metrics
# -----------------------------------------------------------------------------
def clean_text(text: str) -> str:
    if not text:
        return ""

    # strip common verbosity / templating
    text = re.sub(r"^(\s*Answer\s*:)\s*", "", text, flags=re.I)
    text = re.sub(r"^(\s*Caption\s*:)\s*", "", text, flags=re.I)
    text = re.sub(r"^(\s*Description\s*:)\s*", "", text, flags=re.I)

    # remove "I have provided..." style meta commentary if it appears
    text = re.sub(r"\bI have provided\b.*$", "", text, flags=re.I)

    # normalize whitespace
    text = re.sub(r"\s+", " ", text).strip()

    # remove surrounding quotes
    text = text.strip("“”\"' ")

    # if it ended in a dangling connector word, trim it
    words = text.split()
    if words and words[-1].lower() in {"a", "an", "the", "with", "of", "and", "or", "in"}:
        text = " ".join(words[:-1]).strip()

    # final punctuation cleanup
    text = text.rstrip(",;:- ")

    return text


def evaluate_caption(generated: str, reference: str) -> dict:
    if not generated.strip():
        return {"bleu": 0.0, "rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0, "cosine": 0.0}

    bleu = sacrebleu.sentence_bleu(generated, [reference]).score / 100.0
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    scores = scorer.score(reference, generated)

    try:
        vectorizer = TfidfVectorizer().fit([reference, generated])
        vectors = vectorizer.transform([reference, generated])
        cos = cosine_similarity(vectors[0:1], vectors[1:2])[0, 0]
    except Exception:
        cos = 0.0

    return {
        "bleu": float(bleu),
        "rouge1": float(scores["rouge1"].fmeasure),
        "rouge2": float(scores["rouge2"].fmeasure),
        "rougeL": float(scores["rougeL"].fmeasure),
        "cosine": float(cos),
    }


# -----------------------------------------------------------------------------
# Generation (FastVLM-like pattern: decode only new tokens)
# -----------------------------------------------------------------------------
def generate_text(
    model,
    processor,
    image: Image.Image,
    prompt: str,
    max_new_tokens: int = 60,
    do_sample: bool = False,
    temperature: float = 0.7,
    top_p: float = 0.9,
) -> str:
    """
    Returns ONLY the generated continuation (not the prompt),
    by slicing generation after input length (same idea as your FastVLM script).
    """
    model_inputs = processor(text=prompt, images=image, return_tensors="pt").to(model.device)

    input_len = model_inputs["input_ids"].shape[-1]

    gen_kwargs = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "pad_token_id": processor.tokenizer.pad_token_id
            if processor.tokenizer.pad_token_id is not None
            else processor.tokenizer.eos_token_id,
    }

    if do_sample:
        gen_kwargs.update({"temperature": temperature, "top_p": top_p})

    with torch.inference_mode():
        generation = model.generate(**model_inputs, **gen_kwargs)

    # Slice off the prompt tokens
    new_tokens = generation[0][input_len:]
    decoded = processor.decode(new_tokens, skip_special_tokens=True)

    return decoded.strip()


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    IMAGE_PATH = "/home/qurat_fatima/ZeroShot/Inference_zero_FastVLM/ZeroShot_Test.png"

    # Better GT for your shown leaf example (visual-only, no diagnosis)
    GT_CAPTION = "A close-up of a green leaf with red spots and brown patches on its surface."

    print("=" * 70)
    print("PaliGemma Zero-Shot Description / Caption")
    print("=" * 70)
    print(f"Image: {IMAGE_PATH}")
    print(f"Model: {MODEL_ID}")
    print(f"Device: {DEVICE}")
    print(f"GT:    {GT_CAPTION}")

    processor, model = load_model_and_processor(MODEL_ID, DEVICE, DTYPE)
    image = Image.open(IMAGE_PATH).convert("RGB")

    # Prompts like FastVLM testing loop
    # Keep them simple. PaliGemma responds best to short instructions.
    prompts = [
        "caption en",  # short caption
        "Describe the image in one short sentence.",
        "Write one sentence describing only what is visible (no diagnosis).",
        "What is in the picture? One sentence.",
    ]

    best = {"prompt": None, "raw": "", "clean": "", "score": -1.0, "metrics": None}

    for idx, p in enumerate(prompts, 1):
        print("\n" + "─" * 70)
        print(f"Prompt {idx}: {p}")
        print("─" * 70)

        raw = generate_text(
            model=model,
            processor=processor,
            image=image,
            prompt=p,
            max_new_tokens=60,
            do_sample=False,  # deterministic for evaluation
        )

        clean = clean_text(raw)

        print(f"RAW:   {repr(raw)}")
        print(f"CLEAN: {clean}")

        if clean:
            metrics = evaluate_caption(clean.lower(), GT_CAPTION.lower())
            quick_score = (metrics["rouge1"] + metrics["rougeL"]) / 2.0
            print(f"Quick score (avg R1/RL): {quick_score:.4f}")

            if quick_score > best["score"]:
                best.update({"prompt": p, "raw": raw, "clean": clean, "score": quick_score, "metrics": metrics})
        else:
            print("⚠ Empty output")

    print("\n" + "=" * 70)
    print("FINAL (Best Prompt)")
    print("=" * 70)
    if best["prompt"] is None:
        print("No valid output generated.")
    else:
        print(f"Best prompt: {best['prompt']}")
        print(f"Output:      {best['clean']}")
        print(f"GT:          {GT_CAPTION}")
        print("-" * 70)
        for k, v in best["metrics"].items():
            print(f"{k.upper():10s}: {v:.4f}")
    print("=" * 70)
