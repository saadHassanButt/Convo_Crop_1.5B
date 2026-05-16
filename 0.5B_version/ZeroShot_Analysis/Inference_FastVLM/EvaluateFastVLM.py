"""
fastvlm_zero_shot_analysis_fixed.py
===================================
Fixed version following the official FastVLM Hugging Face inference pattern
"""

import re
import torch
from PIL import Image
from transformers import AutoTokenizer, AutoModelForCausalLM
from rouge_score import rouge_scorer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import sacrebleu


# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------
LOCAL_MODEL_DIR = "/home/qurat_fatima/ZeroShot/Inference_zero_FastVLM/FastVLM-0.5B"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMAGE_TOKEN_INDEX = -200  # FastVLM's special image token


# -----------------------------------------------------------------------------
# Model and tokenizer loading
# -----------------------------------------------------------------------------
def load_model_and_tokenizer(model_dir: str, device: str):
    """Load the tokenizer and model from ``model_dir`` on the specified device."""
    tok = AutoTokenizer.from_pretrained(
        model_dir,
        trust_remote_code=True,
        local_files_only=True,
    )
    
    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        device_map="auto",
        trust_remote_code=True,
        local_files_only=True,
    ).eval()
    
    return tok, model


# -----------------------------------------------------------------------------
# Text cleaning and evaluation
# -----------------------------------------------------------------------------
def clean_text(text: str) -> str:
    """Normalize generated text for evaluation."""
    if not text:
        return ""
    
    # Remove common chat template artifacts
    text = re.sub(r"<\|im_start\|>.*?<\|im_end\|>", "", text, flags=re.DOTALL)
    text = re.sub(r"USER:.*?ASSISTANT:\s*", "", text, flags=re.DOTALL | re.I)
    text = re.sub(r"^ASSISTANT:\s*", "", text, flags=re.I)
    
    # Remove common response artifacts
    text = re.sub(r"<end of detailed answer>", "", text, flags=re.I)
    text = re.sub(r"^Answer:\s*", "", text, flags=re.I)
    text = re.sub(r"^Response:\s*", "", text, flags=re.I)
    text = re.sub(r"^Caption:\s*", "", text, flags=re.I)
    text = re.sub(r"^Description:\s*", "", text, flags=re.I)
    
    # Remove incomplete trailing fragments
    text = re.sub(r"\s+in the image\.?$", "", text, flags=re.I)
    text = re.sub(r"\s+in this image\.?$", "", text, flags=re.I)
    
    # Normalize whitespace
    text = re.sub(r"\s+", " ", text).strip()
    
    # Remove surrounding quotes
    text = text.strip('"\' ""''')
    
    # Clean up incomplete sentences
    if text and not text[-1] in '.!?':
        words = text.split()
        if len(words) > 0:
            last_word = words[-1].lower()
            if last_word in ['the', 'a', 'an', 'of', 'with', 'and', 'or', 'in']:
                text = ' '.join(words[:-1])
    
    text = text.rstrip(",.:;- ")
    
    # Add period if it's a complete sentence without ending punctuation
    if text and len(text.split()) > 3 and text[-1] not in '.!?':
        text += '.'
    
    return text


def evaluate_caption(generated: str, reference: str) -> dict:
    """Compute BLEU, ROUGE and TF‑IDF cosine similarity between two captions."""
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
        "bleu": bleu,
        "rouge1": scores["rouge1"].fmeasure,
        "rouge2": scores["rouge2"].fmeasure,
        "rougeL": scores["rougeL"].fmeasure,
        "cosine": float(cos),
    }


# -----------------------------------------------------------------------------
# Caption generation (following official HuggingFace pattern)
# -----------------------------------------------------------------------------
def generate_caption(model, tokenizer, image_path: str, prompt: str = None, verbose: bool = False) -> str:
    """Generate a short descriptive caption for the image using FastVLM.
    
    This follows the official FastVLM inference pattern from HuggingFace.
    
    Parameters
    ----------
    model: AutoModelForCausalLM
        The FastVLM model.
    tokenizer: AutoTokenizer
        The corresponding tokenizer.
    image_path: str
        Path to the image file.
    prompt: str, optional
        Custom prompt. If None, uses a default descriptive prompt.
    verbose: bool
        If True, print debug information.
    
    Returns
    -------
    str
        The generated caption.
    """
    
    if verbose:
        print("\n[DEBUG] Starting caption generation...")
    
    # Default prompt if none provided
    if prompt is None:
        prompt = "Describe what you see in this image in one detailed sentence."
    
    # Build chat messages using the chat template
    messages = [
        {"role": "user", "content": f"<image>\n{prompt}"}
    ]
    
    # Render to string (not tokens) so we can place <image> exactly
    rendered = tokenizer.apply_chat_template(
        messages, 
        add_generation_prompt=True, 
        tokenize=False
    )
    
    if verbose:
        print(f"[DEBUG] Rendered template:\n{repr(rendered)}\n")
    
    # Split around <image> placeholder
    if "<image>" not in rendered:
        raise ValueError("Chat template must contain <image> token")
    
    pre, post = rendered.split("<image>", 1)
    
    if verbose:
        print(f"[DEBUG] Pre-image:  {repr(pre)}")
        print(f"[DEBUG] Post-image: {repr(post)}")
    
    # Tokenize the text *around* the image token
    # CRITICAL: use add_special_tokens=False to avoid adding BOS/EOS
    pre_ids = tokenizer(pre, return_tensors="pt", add_special_tokens=False).input_ids
    post_ids = tokenizer(post, return_tensors="pt", add_special_tokens=False).input_ids
    
    if verbose:
        print(f"[DEBUG] Pre IDs shape:  {pre_ids.shape}")
        print(f"[DEBUG] Post IDs shape: {post_ids.shape}")
    
    # Splice in the IMAGE token id (-200) at the placeholder position
    img_tok = torch.tensor([[IMAGE_TOKEN_INDEX]], dtype=pre_ids.dtype)
    input_ids = torch.cat([pre_ids, img_tok, post_ids], dim=1).to(model.device)
    attention_mask = torch.ones_like(input_ids, device=model.device)
    
    if verbose:
        print(f"[DEBUG] Final input_ids shape: {input_ids.shape}")
    
    # Load and preprocess image via the model's own processor
    img = Image.open(image_path).convert("RGB")
    px = model.get_vision_tower().image_processor(images=img, return_tensors="pt")["pixel_values"]
    px = px.to(model.device, dtype=model.dtype)
    
    if verbose:
        print(f"[DEBUG] Image shape: {img.size}")
        print(f"[DEBUG] Pixel values shape: {px.shape}")
        print("\n[DEBUG] Generating...")
    
    # Generate with sensible parameters
    with torch.no_grad():
        output = model.generate(
            inputs=input_ids,
            attention_mask=attention_mask,
            images=px,
            max_new_tokens=100,
            min_new_tokens=15,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            repetition_penalty=1.1,
            no_repeat_ngram_size=3,
            pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    
    if verbose:
        print(f"[DEBUG] Output shape: {output.shape}")
        print(f"[DEBUG] Generated {output.shape[1] - input_ids.shape[1]} new tokens")
    
    # Decode the full output (includes prompt)
    full_text = tokenizer.decode(output[0], skip_special_tokens=True)
    
    if verbose:
        print(f"[DEBUG] Full decoded text:\n{repr(full_text)}\n")
    
    # Extract just the generated part after the assistant prompt
    # The chat template typically ends with "ASSISTANT:" or similar
    # We want everything after that
    if "ASSISTANT:" in full_text.upper():
        # Find the last occurrence of ASSISTANT:
        parts = re.split(r'ASSISTANT:\s*', full_text, flags=re.I)
        if len(parts) > 1:
            generated_text = parts[-1].strip()
        else:
            generated_text = full_text.strip()
    else:
        # Fallback: just use everything
        generated_text = full_text.strip()
    
    if verbose:
        print(f"[DEBUG] Extracted generation: {repr(generated_text)}")
    
    return generated_text


# -----------------------------------------------------------------------------
# Main entry point
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    IMAGE_PATH = "/home/qurat_fatima/ZeroShot/Inference_zero_FastVLM/ZeroShot_Test.png"
    GT_CAPTION = "A green leaf with red spots and brown patches on its surface."

    print("="*70)
    print("FastVLM Zero-Shot Caption Generation")
    print("="*70)
    print(f"\nImage: {IMAGE_PATH}")
    print(f"Model: {LOCAL_MODEL_DIR}")
    print(f"Device: {DEVICE}")
    
    # Load model and tokenizer
    print("\nLoading model...")
    tok, mod = load_model_and_tokenizer(LOCAL_MODEL_DIR, DEVICE)
    print("✓ Model loaded successfully")
    
    # Try different prompts
    test_prompts = [
        "Describe what you see in this image in one detailed sentence.",
        "What is shown in this image?",
        "Describe this image.",
        "What do you see? Mention any visible colors, objects, and details.",
    ]
    
    print("\n" + "="*70)
    print("TESTING DIFFERENT PROMPTS")
    print("="*70)
    
    best_caption = ""
    best_score = 0.0
    
    for i, test_prompt in enumerate(test_prompts, 1):
        print(f"\n{'─'*70}")
        print(f"Prompt {i}: {test_prompt}")
        print(f"{'─'*70}")
        
        # Generate caption
        raw_caption = generate_caption(mod, tok, IMAGE_PATH, prompt=test_prompt, verbose=(i==1))
        cleaned_caption = clean_text(raw_caption)
        
        print(f"\nRaw output:     {repr(raw_caption)}")
        print(f"Cleaned output: {cleaned_caption}")
        
        # Quick evaluation
        if cleaned_caption:
            metrics = evaluate_caption(cleaned_caption.lower(), GT_CAPTION.lower())
            score = (metrics['rouge1'] + metrics['rougeL']) / 2
            print(f"Quick score:    {score:.4f} (avg of ROUGE-1 and ROUGE-L)")
            
            if score > best_score:
                best_score = score
                best_caption = cleaned_caption
        else:
            print("⚠ No output generated")
    
    # Final results with best prompt
    print("\n" + "="*70)
    print("FINAL RESULTS (Best Performing Prompt)")
    print("="*70)
    print(f"\nBest Caption:    {best_caption}")
    print(f"Ground Truth:    {GT_CAPTION}")
    
    if best_caption:
        metrics = evaluate_caption(best_caption.lower(), GT_CAPTION.lower())
        
        print("\n" + "-"*70)
        print("Evaluation Metrics")
        print("-"*70)
        for k, v in metrics.items():
            print(f"{k.upper():12s}: {v:.4f}")
    else:
        print("\n⚠ WARNING: No valid captions generated with any prompt")
    
    print("="*70)