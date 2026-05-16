import re
import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForVision2Seq

import sacrebleu
from rouge_score import rouge_scorer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

LOCAL_MODEL_DIR = "./SmolVLM-256M-Instruct"  # folder created by download script

# -----------------------------
# Load processor + model (LOCAL)
# -----------------------------
processor = AutoProcessor.from_pretrained(LOCAL_MODEL_DIR, local_files_only=True)

# dtype choice (keep it safe)
if DEVICE == "cuda":
    dtype = torch.bfloat16  # ok on most modern GPUs; switch to float16 if needed
else:
    dtype = torch.float32

model = AutoModelForVision2Seq.from_pretrained(
    LOCAL_MODEL_DIR,
    torch_dtype=dtype,
    local_files_only=True,
).to(DEVICE).eval()



# -----------------------------
# Helpers
def clean_caption(text: str) -> str:
    text = re.sub(r"^\s*(User|Assistant)\s*:\s*", "", text, flags=re.I).strip()
    # If the decoded text still contains a chat transcript, keep only the last line
    text = text.split("\n")[-1].strip()
    text = re.sub(r"\s+", " ", text).strip()

    m = re.search(r"[.!?]", text)
    if m:
        text = text[: m.end()].strip()
    return text



def smolvlm_generate(image_path: str, prompt: str, max_new_tokens: int = 60) -> str:
    image = Image.open(image_path).convert("RGB")
    image.thumbnail((512, 512))  # ensures longest side <= 512

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": prompt},
            ],
        }
    ]

    prompt_text = processor.apply_chat_template(messages, add_generation_prompt=True)
    inputs = processor(text=prompt_text, images=[image], return_tensors="pt",size={"longest_edge": 512}).to(DEVICE)

    with torch.no_grad():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            #temperature=0.0,
        )

    # Decode only the newly generated tokens (not the prompt)
    prompt_len = inputs["input_ids"].shape[-1]
    new_tokens = generated_ids[0][prompt_len:]

    out = processor.decode(new_tokens, skip_special_tokens=True)
    return clean_caption(out)



def evaluate_caption(generated: str, reference: str) -> dict:
    # BLEU (sentence-level, smoothed)
    bleu = sacrebleu.sentence_bleu(generated, [reference]).score / 100.0

    # ROUGE (F1)
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    r = scorer.score(reference, generated)

    # Cosine similarity (TF-IDF)
    vectorizer = TfidfVectorizer().fit([reference, generated])
    vecs = vectorizer.transform([reference, generated])
    cos = cosine_similarity(vecs[0:1], vecs[1:2])[0, 0]

    return {
        "bleu": float(bleu),
        "rouge1": float(r["rouge1"].fmeasure),
        "rouge2": float(r["rouge2"].fmeasure),
        "rougeL": float(r["rougeL"].fmeasure),
        "cosine": float(cos),
    }


# -----------------------------
# Run single image
# -----------------------------
if __name__ == "__main__":
    IMAGE_PATH = "/home/qurat_fatima/ZeroShot/Inference_zero_SmolVLM/ZeroShot_Test.png"  # <-- change
    PROMPT = (
        "Describe this image."
    )

    # Your GT caption (edit to your true annotation)
    GT = "A green rice leaf with brown lesions having whitish centers along the leaf blade."

    generated = smolvlm_generate(IMAGE_PATH, PROMPT, max_new_tokens=25)

    print("\nSMOLVLM OUTPUT:\n", generated)
    print("\nGROUND TRUTH:\n", GT)

    metrics = evaluate_caption(generated, GT)
    print("\nMETRICS")
    print("BLEU:", metrics["bleu"])
    print("ROUGE-1 (F1):", metrics["rouge1"])
    print("ROUGE-2 (F1):", metrics["rouge2"])
    print("ROUGE-L (F1):", metrics["rougeL"])
    print("Cosine (TF-IDF):", metrics["cosine"])
