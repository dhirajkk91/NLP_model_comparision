import os
import sys
import torch
from pypdf import PdfReader
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

MODEL_NAME = "bavest/fin-llama-33b-merged"


def load_model():
    print("Loading Fin-LLaMA model... This may take a while.")
    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
    )

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        device_map="auto",
        torch_dtype=torch.bfloat16,
        quantization_config=quant_config,
    )

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tokenizer.bos_token_id is None:
        tokenizer.bos_token_id = 1

    print("Model loaded.")
    return model, tokenizer


def read_pdf(path: str) -> str:
    print(f"Reading PDF: {path}")
    reader = PdfReader(path)
    texts = []
    for i, page in enumerate(reader.pages, start=1):
        page_text = page.extract_text() or ""
        texts.append(page_text)
        print(f"  Extracted page {i}")
    full_text = "\n".join(texts)
    print("Finished PDF extraction.")
    return full_text


def chunk_text(text: str, max_chars: int = 1200):
    print("Chunking text...")
    chunks = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + max_chars, n)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start = end
    print(f"Created {len(chunks)} chunks.")
    return chunks


def build_prompt_for_chunk(chunk_text: str) -> str:
    question = (
        "Classify the monetary policy sentiment of the following FOMC text as "
        "one of: Positive, Neutral, or Negative. Only answer with one word: "
        "Positive, Neutral, or Negative."
    )
    return f"""
A chat between a curious human and an artificial intelligence assistant. The assistant gives helpful, detailed, and polite answers to the user's question.

### Instruction:
{question}

### Input:
{chunk_text}

### Response:
""".strip()


def classify_chunk(model, tokenizer, chunk_text: str, max_new_tokens: int = 5) -> str:
    prompt = build_prompt_for_chunk(chunk_text)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )

    full_text = tokenizer.decode(output_ids[0], skip_special_tokens=True)

    split_token = "### Response:"
    if split_token in full_text:
        answer = full_text.split(split_token, 1)[1].strip()
    else:
        answer = full_text.strip()

    answer_low = answer.lower()
    if "positive" in answer_low:
        return "positive"
    if "negative" in answer_low:
        return "negative"
    return "neutral"


def aggregate_labels(labels):
    counts = {"positive": 0, "neutral": 0, "negative": 0}
    for lab in labels:
        if lab in counts:
            counts[lab] += 1
    total = sum(counts.values()) or 1
    scores = {k: v / total for k, v in counts.items()}
    best = max(scores.items(), key=lambda x: x[1])[0]
    return scores, best


def main():
    print("Starting Fin-LLaMA FOMC analysis...")

    if len(sys.argv) < 2:
        print("Usage: python finllama.py FOMC.pdf")
        sys.exit(1)

    pdf_path = sys.argv[1]
    print("PDF path argument:", pdf_path)

    if not os.path.isfile(pdf_path):
        print("File not found:", pdf_path)
        sys.exit(1)

    text = read_pdf(pdf_path)
    if not text.strip():
        print("No text extracted from PDF.")
        sys.exit(0)

    print("Document length (chars):", len(text))
    chunks = chunk_text(text, max_chars=1200)

    model, tokenizer = load_model()

    labels = []
    for i, chunk in enumerate(chunks, start=1):
        print(f"\n--- Classifying chunk {i}/{len(chunks)} ---")
        label = classify_chunk(model, tokenizer, chunk)
        labels.append(label)
        print("Chunk sentiment:", label)

    scores, best_overall = aggregate_labels(labels)

    print("\nOverall sentiment distribution:")
    for k, v in scores.items():
        print(f"  {k}: {v:.3f}")

    print(f"\nOverall FOMC sentiment: {best_overall.upper()}")


if __name__ == "__main__":
    main()
