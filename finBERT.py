import sys
import os
from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline
from pypdf import PdfReader  # pip install pypdf

MODEL_NAME = "ProsusAI/finbert"

def load_finbert():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
    return pipeline(
        "text-classification",
        model=model,
        tokenizer=tokenizer,
        return_all_scores=True,
        truncation=True,
    )

def read_txt(path):
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()

def read_pdf(path):
    reader = PdfReader(path)
    texts = []
    for page in reader.pages:
        page_text = page.extract_text() or ""
        texts.append(page_text)
    return "\n".join(texts)

def chunk_text(text, max_chars=1000):
    chunks = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + max_chars, n)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start = end
    return chunks

def aggregate(results):
    totals = {"positive": 0.0, "neutral": 0.0, "negative": 0.0}
    count = 0

    for res in results:
        if isinstance(res, dict):
            labels_scores = [res]
        else:
            labels_scores = res

        for item in labels_scores:
            label = item["label"].lower()
            if label in totals:
                totals[label] += item["score"]
        count += 1

    if count == 0:
        return totals, count

    for k in totals:
        totals[k] /= count

    return totals, count

def main():
    if len(sys.argv) < 2:
        print("Usage: python analyze_doc.py <path_to_pdf_or_txt>")
        sys.exit(1)

    path = sys.argv[1]
    ext = os.path.splitext(path)[1].lower()

    if ext == ".pdf":
        text = read_pdf(path)
    else:
        text = read_txt(path)

    if not text.strip():
        print("No text found in document.")
        sys.exit(0)

    print("Document length (chars):", len(text))

    chunks = chunk_text(text, max_chars=1000)
    print("Number of chunks:", len(chunks))

    finbert = load_finbert()

    all_results = []
    batch_size = 8
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i:i+batch_size]
        batch_results = finbert(batch)
        all_results.extend(batch_results)
        print(f"Processed {min(i+batch_size, len(chunks))}/{len(chunks)} chunks", end="\r")

    totals, count = aggregate(all_results)

    print("\n\nOverall sentiment (average over chunks):")
    for label, score in totals.items():
        print(f"  {label}: {score:.4f}")
    best_label = max(totals.items(), key=lambda x: x[1])[0]
    print(f"\nOverall label: {best_label.upper()} based on {count} chunks")

if __name__ == "__main__":
    main()
