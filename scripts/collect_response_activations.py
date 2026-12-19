"""Collect layer-20 activations at the start of the assistant's answer."""

import argparse
from pathlib import Path

import inkling2
import mlx.core as mx
import numpy as np
from mlx_lm import load
from optiq.models import install_vendored

from scripts.check_steering import MODEL_ID, capture_last_token
from scripts.response_language_data import ANSWER_HEADER, answer_prefix_ids, examples


DATA_DIR = Path(__file__).resolve().parents[1] / "data"
SPLITS = ("train", "validation", "test")
LAYER = 20


def save_split(path, split, vectors, rows, token_counts, **metadata):
    labels = np.array([row["label"] for row in rows], dtype=np.int64)
    np.savez(
        path,
        **{f"X_{split}": vectors, f"y_{split}": labels},
        pair_ids=np.array([row["pair_id"] for row in rows]),
        topics=np.array([row["topic"] for row in rows]),
        input_languages=np.array([row["input_language"] for row in rows]),
        texts=np.array([row["text"] for row in rows]),
        system_instructions=np.array([row["messages"][0]["content"] for row in rows]),
        answer_instructions=np.array([row["messages"][-1]["content"] for row in rows]),
        token_counts=np.array(token_counts),
        model_id=np.array(MODEL_ID),
        answer_header=np.array(ANSWER_HEADER),
        **metadata,
    )
    print(f"Saved {path.name}: {vectors.shape}, labels {np.bincount(labels).tolist()}", flush=True)


def collect_split(lm, tokenizer, split):
    rows = examples(split)
    width = lm.args.hidden_size
    header_ids = tokenizer.encode(ANSWER_HEADER, add_special_tokens=False)
    vectors = np.empty((len(rows), width), dtype=np.float32)
    token_counts = []

    for index, row in enumerate(rows):
        ids = answer_prefix_ids(tokenizer, row["messages"])
        if not header_ids or ids[-len(header_ids):] != header_ids:
            raise RuntimeError(f"Answer header missing for {row['pair_id']}.")
        vector = capture_last_token(lm, mx.array([ids]))
        if vector.shape != (width,) or not np.isfinite(vector).all():
            raise RuntimeError(f"Invalid activation for {row['pair_id']}.")
        vectors[index] = vector
        token_counts.append(len(ids))
        if (index + 1) % 20 == 0 or index + 1 == len(rows):
            print(f"{split}: {index + 1}/{len(rows)} activations", flush=True)

    path = DATA_DIR / f"layer20_response_language_{split}.npz"
    save_split(
        path, split, vectors, rows, token_counts,
        layer=np.array(LAYER),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("all", *SPLITS), default="all")
    args = parser.parse_args()

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    inkling2.install()
    install_vendored()
    model, tokenizer = load(MODEL_ID)
    lm = model.model.language_model
    for split in SPLITS if args.split == "all" else (args.split,):
        collect_split(lm, tokenizer, split)


if __name__ == "__main__":
    main()
