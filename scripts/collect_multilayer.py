"""Collect last-token activations at selected Inkling layer visits.

Saved activation arrays have shape (examples, visits, hidden_size). The
corresponding visit_ids and layer_ids are stored in each archive.
"""

import argparse

import inkling2
import mlx.core as mx
import numpy as np
from mlx_lm import load
from optiq.models import install_vendored

from scripts.collect_response_activations import DATA_DIR, MODEL_ID, SPLITS, save_split
from scripts.response_language_data import ANSWER_HEADER, answer_prefix_ids, examples


DEFAULT_VISITS = (5, 11, 23, 35, 44, 47)


def capture_visits(lm, inputs, visit_ids):
    """Return a dictionary of selected activations from one forward pass."""
    targets = set(visit_ids)
    captured = {}

    def capture_visit(visit_idx, vector):
        if visit_idx in targets:
            if visit_idx in captured:
                raise RuntimeError(f"Visit {visit_idx} was captured twice.")
            captured[visit_idx] = np.array(vector.astype(mx.float32))

    lm(inputs, capture_visit=capture_visit)
    missing = targets - captured.keys()
    if missing:
        raise RuntimeError(f"Missing layer visits: {sorted(missing)}.")
    return captured


def collect_split(lm, tokenizer, split, visit_ids):
    rows = examples(split)
    width = lm.args.hidden_size
    header_ids = tokenizer.encode(ANSWER_HEADER, add_special_tokens=False)
    vectors = np.empty((len(rows), len(visit_ids), width), dtype=np.float32)
    token_counts = []

    for index, row in enumerate(rows):
        ids = answer_prefix_ids(tokenizer, row["messages"])
        if not header_ids or ids[-len(header_ids):] != header_ids:
            raise RuntimeError(f"Answer header missing for {row['pair_id']}.")
        captured = capture_visits(lm, mx.array([ids]), visit_ids)
        for column, visit_idx in enumerate(visit_ids):
            vector = captured[visit_idx]
            if vector.shape != (width,) or not np.isfinite(vector).all():
                raise RuntimeError(f"Invalid activation for {row['pair_id']}, visit {visit_idx}.")
            vectors[index, column] = vector
        token_counts.append(len(ids))
        if (index + 1) % 20 == 0 or index + 1 == len(rows):
            print(f"{split}: {index + 1}/{len(rows)} examples", flush=True)

    physical_layers = {id(layer): index for index, layer in enumerate(lm.layers)}
    layer_ids = [physical_layers[id(lm.layer_visits[visit])] for visit in visit_ids]
    path = DATA_DIR / f"multilayer_response_language_{split}.npz"
    save_split(
        path, split, vectors, rows, token_counts,
        visit_ids=np.array(visit_ids, dtype=np.int64),
        layer_ids=np.array(layer_ids, dtype=np.int64),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("all", *SPLITS), default="all")
    parser.add_argument("--visits", nargs="+", type=int, default=DEFAULT_VISITS)
    args = parser.parse_args()
    visit_ids = tuple(args.visits)
    if len(set(visit_ids)) != len(visit_ids) or min(visit_ids) < 0:
        parser.error("--visits must contain unique, nonnegative indices.")

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    inkling2.install()
    install_vendored()
    model, tokenizer = load(MODEL_ID)
    lm = model.model.language_model
    if max(visit_ids) >= len(lm.layer_visits):
        parser.error(f"Visit indices must be less than {len(lm.layer_visits)}.")

    print(f"Collecting visits {list(visit_ids)}", flush=True)
    for split in SPLITS if args.split == "all" else (args.split,):
        collect_split(lm, tokenizer, split, visit_ids)


if __name__ == "__main__":
    main()
