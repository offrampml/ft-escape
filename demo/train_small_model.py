"""Train the demo's "small model" on CPU and write ft-escape prediction files for val and test.

The model is TF-IDF (word 1-2 grams + character 2-5 grams) + multinomial logistic regression. It stands in for the
LoRA-tuned 1-9B model the train-plan recipe produces on a GPU: ft-escape only consumes prediction files, so the parity
and cascade math is identical whichever model wrote them. Latency is measured per example, one request at a time.

Usage: python train_small_model.py work/converted work/preds
"""

from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline, make_union

SEED = 0


def load(split_file: Path) -> tuple[list[str], list[str], list[str]]:
    """Return (ids, texts, labels) from an ft-escape split file."""
    ids, texts, labels = [], [], []
    for line in open(split_file, encoding="utf-8"):
        row = json.loads(line)
        ids.append(row["id"])
        texts.append(next(m["content"] for m in reversed(row["messages"]) if m["role"] == "user"))
        labels.append(row["target"])
    return ids, texts, labels


def main(converted: str, out_dir: str) -> None:
    splits = Path(converted) / "splits"
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    _, x_train, y_train = load(splits / "train.jsonl")
    model = make_pipeline(
        make_union(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1),
                   TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=2)),
        LogisticRegression(C=20, max_iter=3000, random_state=SEED))
    t0 = time.perf_counter()
    model.fit(x_train, y_train)
    train_s = time.perf_counter() - t0
    classes = list(model.classes_)
    summary = {"model": "tfidf(word 1-2, char_wb 2-5) + logistic regression (C=20)", "n_train": len(x_train),
               "train_seconds": round(train_s, 1)}

    for split in ("val", "test"):
        ids, texts, labels = load(splits / f"{split}.jsonl")
        probs = model.predict_proba(texts)
        latencies = []
        for text in texts:  # one request at a time, like serving
            t = time.perf_counter()
            model.predict_proba([text])
            latencies.append((time.perf_counter() - t) * 1000)
        rows, correct = [], 0
        for rid, p, lat, gold in zip(ids, probs, latencies, labels):
            best = int(p.argmax())
            correct += classes[best] == gold
            rows.append({"id": rid, "prediction": classes[best], "confidence": round(float(p[best]), 6),
                         "probs": {c: round(float(v), 6) for c, v in zip(classes, p) if v >= 1e-6},
                         "latency_ms": round(lat, 3)})
        with open(out / f"small_{split}.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
        summary[split] = {"n": len(rows), "accuracy": round(correct / len(rows), 4),
                          "latency_ms_p50": round(statistics.median(latencies), 3),
                          "latency_ms_p99": round(sorted(latencies)[int(0.99 * (len(latencies) - 1))], 3)}
    (out / "small_model_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
