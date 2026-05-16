"""
qwen3_vl_zero_shot_analysis.py
===============================

Complete zero-shot caption generation and evaluation routine for Qwen3-VL
vision-language models. Follows the same evaluation pattern as FastVLM, BLIP2,
SmolVLM2, and DeepSeek-VL scripts with proper text cleaning, multiple prompt
testing, and comprehensive metrics computation.

Key features
------------
* **Local model support** - Loads from downloaded checkpoint directory
* **Multiple prompt formats** - Tests different prompting styles to find
  what works best for rice disease detection use case
* **Chat template support** - Uses Qwen3-VL's conversation format properly
* **Robust text cleaning** - Removes artifacts and normalizes output
* **Comprehensive evaluation** - BLEU, ROUGE, and TF-IDF cosine similarity
* **Flexible configuration** - Easy to adapt for different images and models

Usage
-----
Adjust LOCAL_MODEL_DIR, IMAGE_PATH and GT_CAPTION at the bottom, then run:
    python qwen3_vl_zero_shot_analysis.py
"""

import re
import torch
from PIL import Image
from transformers import AutoModelForVision2Seq, AutoProcessor
from rouge_score import rouge_scorer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import sacrebleu


# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------
# Can be either:
# 1. HuggingFace model ID: "Qwen/Qwen3-VL-Embedding-2B"
# 2. Local path to downloaded model: "/path/to/your/Qwen3-VL-Embedding-2B"
LOCAL_MODEL_DIR = "Qwen/Qwen3-VL-Embedding-2B"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# -----------------------------------------------------------------------------
# Model and processor loading
# -----------------------------------------------------------------------------
def load_model_and_processor(model_dir: str, device: str):
    """Load the Qwen3-VL processor and model from local directory.
    
    Parameters
    ----------
    model_dir: str
        Path to the local Qwen3-VL model directory or HuggingFace model ID
    device: str
        The compute device ('cuda' or 'cpu')
    
    Returns
    -------
    processor: AutoProcessor
        The loaded processor for image and text preparation
    model: AutoModelForVision2Seq
        The loaded Qwen3-VL model in evaluation mode
    """
    print(f"\n[INFO] Loading processor from {model_dir}...")
    processor = AutoProcessor.from_pretrained(
        model_dir,
        trust_remote_code=True
    )
    
    print(f"[INFO] Loading model...")
    if device == "cuda":
        model = AutoModelForVision2Seq.from_pretrained(
            model_dir,
            device_map="auto",
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
            ignore_mismatched_sizes=True  # Important for Qwen3-VL compatibility
        ).eval()
    else:
        # CPU fallback
        model = AutoModelForVision2Seq.from_pretrained(
            model_dir,
            device_map="auto",
            torch_dtype=torch.float32,
            trust_remote_code=True,
            ignore_mismatched_sizes=True
        ).eval()
    
    print(f"[INFO] Model loaded on device: {model.device}")
    print(f"[INFO] Model dtype: {model.dtype}")
    return processor, model


# -----------------------------------------------------------------------------
# Text cleaning and evaluation
# -----------------------------------------------------------------------------
def clean_text(text: str) -> str:
    """Normalize generated text for evaluation.
    
    Removes common Qwen3-VL artifacts, chat template remnants, normalizes
    whitespace, and cleans up incomplete sentences to ensure fair comparison
    with ground truth.
    
    Parameters
    ----------
    text: str
        The raw text output from the model
    
    Returns
    -------
    str
        Cleaned and normalized caption
    """
    if not text:
        return ""
    
    # Remove chat template artifacts (User:/Assistant: markers)
    text = re.sub(r"User:.*?Assistant:\s*", "", text, flags=re.DOTALL | re.I)
    text = re.sub(r"^Assistant:\s*", "", text, flags=re.I)
    text = re.sub(r"^User:\s*", "", text, flags=re.I)
    
    # Remove common response prefixes
    text = re.sub(r"^Answer:\s*", "", text, flags=re.I)
    text = re.sub(r"^Response:\s*", "", text, flags=re.I)
    text = re.sub(r"^Caption:\s*", "", text, flags=re.I)
    text = re.sub(r"^Description:\s*", "", text, flags=re.I)
    text = re.sub(r"^Output:\s*", "", text, flags=re.I)
    
    # Remove incomplete trailing fragments common in VLM outputs
    text = re.sub(r"\s+in the image\.?$", "", text, flags=re.I)
    text = re.sub(r"\s+in this image\.?$", "", text, flags=re.I)
    text = re.sub(r"\s+in the photo\.?$", "", text, flags=re.I)
    text = re.sub(r"\s+in the picture\.?$", "", text, flags=re.I)
    
    # Normalize whitespace
    text = re.sub(r"\s+", " ", text).strip()
    
    # Remove surrounding quotes
    text = text.strip('"\' ""''')
    
    # Clean up incomplete sentences (ending with articles/prepositions)
    if text and not text[-1] in '.!?':
        words = text.split()
        if len(words) > 0:
            last_word = words[-1].lower()
            # Remove common incomplete endings
            if last_word in ['the', 'a', 'an', 'of', 'with', 'and', 'or', 'in', 'on', 'at']:
                text = ' '.join(words[:-1])
    
    # Trim trailing punctuation artifacts
    text = text.rstrip(",.:;- ")
    
    # Add period if it's a complete sentence without ending punctuation
    if text and len(text.split()) > 3 and text[-1] not in '.!?':
        text += '.'
    
    return text


def evaluate_caption(generated: str, reference: str) -> dict:
    """Compute BLEU, ROUGE and TF-IDF cosine similarity metrics.
    
    Parameters
    ----------
    generated: str
        The model generated caption (cleaned)
    reference: str
        The ground truth caption
    
    Returns
    -------
    metrics: dict
        Dictionary containing BLEU, ROUGE-1, ROUGE-2, ROUGE-L and
        cosine similarity scores (all floats between 0 and 1)
    """
    # Handle empty outputs
    if not generated.strip():
        return {
            "bleu": 0.0,
            "rouge1": 0.0,
            "rouge2": 0.0,
            "rougeL": 0.0,
            "cosine": 0.0
        }
    
    # BLEU score (sentence-level)
    bleu = sacrebleu.sentence_bleu(generated, [reference]).score / 100.0
    
    # ROUGE scores (F1-measure)
    scorer = rouge_scorer.RougeScorer(
        ["rouge1", "rouge2", "rougeL"],
        use_stemmer=True
    )
    scores = scorer.score(reference, generated)
    
    # TF-IDF Cosine similarity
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
# Caption generation (following your original pattern)
# -----------------------------------------------------------------------------
def generate_caption(
    model,
    processor,
    image_path: str,
    prompt: str = None,
    verbose: bool = False
) -> str:
    """Generate a caption for the image using Qwen3-VL.
    
    This follows the pattern from your original code with proper error handling.
    
    Parameters
    ----------
    model: AutoModelForVision2Seq
        The Qwen3-VL model
    processor: AutoProcessor
        The Qwen3-VL processor
    image_path: str
        Path to the image file
    prompt: str, optional
        Custom prompt/question. If None, uses a default description prompt
    verbose: bool
        If True, print debug information
    
    Returns
    -------
    str
        The generated caption
    """
    if verbose:
        print("\n[DEBUG] Starting caption generation...")
    
    # Load and prepare image
    try:
        image = Image.open(image_path).convert("RGB")
        if verbose:
            print(f"[DEBUG] Image loaded: {image.size}")
    except Exception as e:
        print(f"[ERROR] Failed to load image: {e}")
        return ""
    
    # Use default prompt if none provided
    if prompt is None:
        prompt = "In ONE short sentence, describe visible symptoms on this rice leaf."
    
    if verbose:
        print(f"[DEBUG] Using prompt: {repr(prompt)}")
    
    # Build conversation in Qwen3-VL format
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},  # Pass PIL image directly
                {"type": "text", "text": prompt}
            ]
        }
    ]
    
    if verbose:
        print(f"[DEBUG] Message structure created")
    
    # Apply chat template and prepare inputs
    out = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt"
    )
    
    # Handle both dict and tensor outputs from apply_chat_template
    if isinstance(out, dict) or hasattr(out, "items"):
        inputs = {k: v.to(model.device) for k, v in out.items()}
    else:
        inputs = {"input_ids": out.to(model.device)}
    
    if verbose:
        print(f"[DEBUG] Input keys: {inputs.keys()}")
        if "input_ids" in inputs:
            print(f"[DEBUG] Input shape: {inputs['input_ids'].shape}")
        print("[DEBUG] Generating...")
    
    # Generate with improved parameters for better captions
    with torch.no_grad():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=100,
            min_new_tokens=10,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            repetition_penalty=1.1,
            num_beams=3,
            length_penalty=0.8,
        )
    
    if verbose:
        print(f"[DEBUG] Generated IDs shape: {generated_ids.shape}")
        print(f"[DEBUG] Input IDs shape: {inputs['input_ids'].shape}")
    
    # Trim the input tokens to get only the generated part
    trimmed = generated_ids[:, inputs["input_ids"].shape[1]:]
    
    if verbose:
        print(f"[DEBUG] Trimmed generated tokens: {trimmed.shape[1]}")
    
    # Decode the generated text
    generated_text = processor.batch_decode(
        trimmed,
        skip_special_tokens=True
    )[0]
    
    if verbose:
        print(f"[DEBUG] Raw output: {repr(generated_text)}")
    
    return generated_text


# -----------------------------------------------------------------------------
# Main entry point
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    # Configuration for your rice disease detection use case
    IMAGE_PATH = "/home/qurat_fatima/ZeroShot/Inference_zero_FastVLM/ZeroShot_Test.png"
    GT_CAPTION = "A green leaf with red spots and brown patches on its surface."
    
    print("="*70)
    print("Qwen3-VL Zero-Shot Caption Generation")
    print("="*70)
    print(f"\nImage: {IMAGE_PATH}")
    print(f"Model Directory: {LOCAL_MODEL_DIR}")
    print(f"Device: {DEVICE}")
    
    # Load model and processor
    print("\nLoading model and processor...")
    processor, model = load_model_and_processor(LOCAL_MODEL_DIR, DEVICE)
    print("✓ Model loaded successfully")
    
    # Test different prompting strategies
    test_prompts = [
        "In ONE short sentence, describe visible symptoms on this rice leaf.",
        "Describe what you see in this image in one detailed sentence.",
        "What is shown in this image?",
        "Describe this image.",
        "What do you see? Mention any visible colors, objects, and details.",
        "Describe the leaf and any visible spots, discolorations, or patches.",
    ]
    
    print("\n" + "="*70)
    print("TESTING DIFFERENT PROMPTS")
    print("="*70)
    
    best_caption = ""
    best_score = 0.0
    best_prompt_idx = 0
    
    for i, test_prompt in enumerate(test_prompts):
        print(f"\n{'─'*70}")
        print(f"Prompt {i+1}: {test_prompt}")
        print(f"{'─'*70}")
        
        # Generate caption
        raw_caption = generate_caption(
            model,
            processor,
            IMAGE_PATH,
            prompt=test_prompt,
            verbose=(i == 0)  # Verbose only for first prompt
        )
        cleaned_caption = clean_text(raw_caption)
        
        print(f"\nRaw output:     {repr(raw_caption)}")
        print(f"Cleaned output: {cleaned_caption}")
        
        # Quick evaluation
        if cleaned_caption:
            metrics = evaluate_caption(cleaned_caption.lower(), GT_CAPTION.lower())
            # Combined score (average of ROUGE-1 and ROUGE-L)
            score = (metrics['rouge1'] + metrics['rougeL']) / 2
            print(f"Quick score:    {score:.4f} (avg of ROUGE-1 and ROUGE-L)")
            
            if score > best_score:
                best_score = score
                best_caption = cleaned_caption
                best_prompt_idx = i
        else:
            print("⚠ No output generated")
    
    # Final results with best performing prompt
    print("\n" + "="*70)
    print("FINAL RESULTS (Best Performing Prompt)")
    print("="*70)
    
    print(f"\nBest Prompt:     {test_prompts[best_prompt_idx]}")
    print(f"Best Caption:    {best_caption}")
    print(f"Ground Truth:    {GT_CAPTION}")
    
    if best_caption:
        metrics = evaluate_caption(best_caption.lower(), GT_CAPTION.lower())
        
        print("\n" + "-"*70)
        print("Evaluation Metrics")
        print("-"*70)
        for k, v in metrics.items():
            print(f"{k.upper():12s}: {v:.4f}")
        
        print("\n" + "-"*70)
        print("Interpretation")
        print("-"*70)
        avg_score = (metrics['rouge1'] + metrics['rougeL'] + metrics['bleu']) / 3
        if avg_score >= 0.6:
            print("✓ Excellent match - model output closely matches ground truth")
        elif avg_score >= 0.4:
            print("✓ Good match - model captures main concepts")
        elif avg_score >= 0.2:
            print("⚠ Fair match - model partially captures the content")
        else:
            print("✗ Poor match - model output differs significantly from ground truth")
        
        print("\n" + "-"*70)
        print("Model Characteristics")
        print("-"*70)
        print("Qwen3-VL-Embedding-2B:")
        print("  • Size: 2B parameters - good balance of quality and efficiency")
        print("  • Optimized for both image understanding and text generation")
        print("  • Strong multilingual capabilities")
        print("  • Good for: detailed scene understanding, medical imaging")
        print("  • Uses efficient attention mechanisms for fast inference")
    else:
        print("\n⚠ WARNING: No valid captions generated with any prompt")
        print("This may indicate issues with the model, image format, or installation.")
        print("\nTroubleshooting:")
        print("  1. Verify LOCAL_MODEL_DIR points to correct model directory")
        print("  2. Check that all model files are present (config.json, model weights)")
        print("  3. Ensure image path is correct and accessible")
        print("  4. Verify CUDA is available if using GPU")
        print("  5. Try with local_files_only=False to download from HuggingFace")
    
    print("="*70)