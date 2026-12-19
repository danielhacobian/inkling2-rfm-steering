"""Compare steering settings on the held-out response-language prompts."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re
import subprocess

import inkling2
from mlx_lm import load, stream_generate
from mlx_lm.sample_utils import make_sampler
from optiq.models import install_vendored

from scripts.check_steering import MODEL_ID
from scripts.response_language_data import answer_prefix_ids, evaluation_examples
from scripts.steering import (
    CONCEPT_FILES, DATA_DIR, SPANISH_STRENGTH, SPANISH_VISITS, SteeredModel,
    load_direction_set,
)


def repetitive_reply(text):
    """Flag obvious character or phrase repetition for manual quality review."""
    if re.search(r"([^\s])\1{11,}", text):
        return True
    if re.search(r"([^\s]{2,12})\1{5,}", text):
        return True
    words = re.findall(r"\w+", text.casefold())
    for width in range(1, min(12, len(words) // 4) + 1):
        for start in range(len(words) - 4 * width + 1):
            phrase = words[start : start + width]
            if words[start : start + 4 * width] == phrase * 4:
                return True
    return False


def classify_replies(results):
    """Score reply language locally using macOS NaturalLanguage."""
    detector = Path(__file__).with_name("detect_language.swift")
    lines = "".join(json.dumps(row["reply"], ensure_ascii=False) + "\n" for row in results)
    process = subprocess.run(
        ["swift", str(detector)], input=lines, text=True, capture_output=True, check=True
    )
    labels = [json.loads(line) for line in process.stdout.splitlines()]
    if len(labels) != len(results):
        raise RuntimeError("Language detector returned the wrong number of results.")
    for row, label in zip(results, labels):
        row.update(label)


def evaluate(rows, settings, max_tokens):
    """Generate with a fresh cache per row and setting; keep full replies."""
    inkling2.install()
    install_vendored()
    model, tokenizer = load(MODEL_ID)
    tokenizer.add_eos_token("<|end_message|>")
    sampler = make_sampler(temp=0.0)
    results = []

    for i, row in enumerate(rows, start=1):
        ids = answer_prefix_ids(tokenizer, row["messages"])
        for setting in settings:
            steered = SteeredModel(model, steering_by_visit=setting["offsets"])
            pieces = []
            for response in stream_generate(
                steered, tokenizer, ids, max_tokens=max_tokens, sampler=sampler
            ):
                pieces.append(response.text)
            reply = "".join(pieces)
            results.append({
                **{key: row[key] for key in ("pair_id", "topic", "input_language", "text")},
                **{key: value for key, value in setting.items() if key != "offsets"},
                "model_id": MODEL_ID,
                "max_tokens": max_tokens,
                "reply": reply,
                "tokens": response.generation_tokens,
                "finish_reason": response.finish_reason,
                "repetitive": repetitive_reply(reply),
            })
        print(f"Generated {i}/{len(rows)} prompts across {len(settings)} settings", flush=True)

    return results


def setting(name, profile, strength, visits=None, scaling="relative"):
    visits = profile.visit_ids if visits is None else tuple(visits)
    return {
        "setting": name,
        "strength": strength,
        "visits": list(visits),
        "scaling": scaling,
        "offsets": profile.offsets(strength, visits, scaling=scaling),
    }


def save_results(results, output):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    # Save the raw replies first, so a detector failure does not lose generation.
    with output.open("w") as stream:
        for row in results:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    classify_replies(results)
    with output.open("w") as stream:
        for row in results:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    for name in dict.fromkeys(row["setting"] for row in results):
        rows = [row for row in results if row["setting"] == name]
        print(
            f"{name}: {dict(Counter(row['language'] for row in rows))}; "
            f"truncated {sum(row['finish_reason'] == 'length' for row in rows)}/{len(rows)}, "
            f"repetitive {sum(repetitive_reply(row['reply']) for row in rows)}/{len(rows)}"
        )
    print(f"Saved {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--strength", type=float, default=SPANISH_STRENGTH)
    parser.add_argument("--visits", nargs="+", type=int, default=SPANISH_VISITS)
    parser.add_argument("--scaling", choices=("relative", "uniform"), default="relative")
    parser.add_argument("--max-tokens", type=int, default=96)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.max_tokens < 1:
        parser.error("--max-tokens must be positive.")
    if not math.isfinite(args.strength) or args.strength <= 0:
        parser.error("--strength must be finite and positive for evaluation.")

    profile = load_direction_set(DATA_DIR / CONCEPT_FILES["spanish"])
    single = load_direction_set(DATA_DIR / CONCEPT_FILES["spanish-layer20"])
    try:
        settings = [
            setting("baseline", single, 0),
            setting("single_positive", single, args.strength),
            setting("multi_positive", profile, args.strength, args.visits, args.scaling),
            setting("multi_negative", profile, -args.strength, args.visits, args.scaling),
        ]
    except ValueError as error:
        parser.error(str(error))

    results = evaluate(evaluation_examples(args.split), settings, args.max_tokens)
    output = args.output or DATA_DIR / f"steering_eval_{args.split}.jsonl"
    save_results(results, output)


if __name__ == "__main__":
    main()
