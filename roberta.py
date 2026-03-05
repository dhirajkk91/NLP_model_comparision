import sys
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    pipeline,
)

MODEL_NAME = "FacebookAI/xlm-roberta-base"

NUM_LABELS = 3
ID2LABEL = {0: "negative", 1: "neutral", 2: "positive"}
LABEL2ID = {v: k for k, v in ID2LABEL.items()}


def load_xlmr_sentiment():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=NUM_LABELS,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )

    clf = pipeline(
        "text-classification",
        model=model,
        tokenizer=tokenizer,
        return_all_scores=True,
        truncation=True,
    )
    return clf


def read_file(path: str) -> str:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()


def chunk_text(text: str, max_chars: int = 1000):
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


def aggregate_scores(all_results):
    # all_results: list of list[{"label": str, "score": float}]
    totals = {"positive": 0.0, "neutral": 0.0, "negative": 0.0}
    count = 0

    for res in all_results:
        # Safety: if res is a dict, wrap it; if it's something else, skip
        if isinstance(res, dict):
            cur = [res]
        elif isinstance(res, list):
            cur = res
        else:
            continue

        for item in cur:
            if not isinstance(item, dict) or "label" not in item:
                continue
            label = str(item["label"]).lower()
            if label in totals:
                totals[label] += float(item["score"])
        count += 1

    if count == 0:
        return totals, count

    for k in totals:
        totals[k] /= count

    return totals, count


def main():
    if len(sys.argv) < 2:
        print("Usage: python roberta.py <path_to_txt_file>")
        sys.exit(1)

    file_path = sys.argv[1]
    text = read_file(file_path)

    if not text.strip():
        print("No text found.")
        sys.exit(0)

    print("Document length (chars):", len(text))
    chunks = chunk_text(text, max_chars=1000)
    print("Number of chunks:", len(chunks))

    clf = load_xlmr_sentiment()

    all_results = []

    # First chunk: inspect shape and print it once
    print("Inspecting pipeline output shape on first chunk...")
    first_res = clf(chunks[0])
    print("Raw first_res:", first_res)

    # Normalize first_res
    if isinstance(first_res, list):
        if len(first_res) > 0 and isinstance(first_res[0], dict):
            # pattern: [ {label, score}, ... ]
            all_results.append(first_res)
        elif len(first_res) > 0 and isinstance(first_res[0], list):
            # pattern: [ [ {label, score}, ... ] ]
            all_results.append(first_res[0])
    elif isinstance(first_res, dict):
        all_results.append([first_res])

    # Remaining chunks
    for i, chunk in enumerate(chunks[1:], start=2):
        res = clf(chunk)
        if isinstance(res, list):
            if len(res) > 0 and isinstance(res[0], dict):
                all_results.append(res)
            elif len(res) > 0 and isinstance(res[0], list):
                all_results.append(res[0])
        elif isinstance(res, dict):
            all_results.append([res])
        print(f"Processed chunk {i}/{len(chunks)}", end="\r")

    totals, count = aggregate_scores(all_results)

    print("\n\nOverall sentiment (average over chunks):")
    for label, score in totals.items():
        print(f"  {label}: {score:.4f}")


if __name__ == "__main__":
    main()
