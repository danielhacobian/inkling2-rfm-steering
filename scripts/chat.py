import argparse
import math
from pathlib import Path

import inkling2
from mlx_lm import load, stream_generate
from mlx_lm.sample_utils import make_sampler
from optiq.models import install_vendored

from scripts.check_steering import MODEL_ID
from scripts.response_language_data import answer_prefix_ids
from scripts.steering import (
    CONCEPT_FILES, DATA_DIR, SPANISH_STRENGTH, SPANISH_VISITS, SteeredModel,
    load_direction_set,
)


def reply(model, tokenizer, messages, sampler, max_tokens):
    prompt_ids = answer_prefix_ids(tokenizer, messages)
    pieces = []
    for response in stream_generate(
        model, tokenizer, prompt_ids, max_tokens=max_tokens, sampler=sampler
    ):
        pieces.append(response.text)
        print(response.text, end="", flush=True)
    print()
    return "".join(pieces)


def main():
    parser = argparse.ArgumentParser(description="Chat with Inkling using optional RFM steering.")
    parser.add_argument("prompt", nargs="?", help="Omit to start an interactive chat.")
    parser.add_argument("--concept", choices=tuple(CONCEPT_FILES), default="spanish")
    parser.add_argument("--direction", type=Path, help="Override the concept's direction file.")
    parser.add_argument(
        "--strength", type=float, default=0.0,
        help=f"Signed strength (0 disables steering; Spanish validation setting: {SPANISH_STRENGTH:g}).",
    )
    parser.add_argument(
        "--visits", nargs="+", type=int,
        help="Select fitted layer visits (Spanish default: 11 23 35 44 47).",
    )
    parser.add_argument(
        "--scaling", choices=("relative", "uniform"), default="relative",
        help="Scale the offsets by layer activation norms or use equal magnitudes.",
    )
    parser.add_argument("--max-tokens", type=int, default=256)
    args = parser.parse_args()

    if not math.isfinite(args.strength):
        parser.error("--strength must be finite.")
    if args.max_tokens < 1:
        parser.error("--max-tokens must be positive.")

    steering_by_visit = None
    if args.strength or args.visits is not None or args.direction is not None:
        path = args.direction or DATA_DIR / CONCEPT_FILES[args.concept]
        try:
            profile = load_direction_set(path)
            visits = args.visits
            if visits is None and args.direction is None and args.concept == "spanish":
                visits = SPANISH_VISITS
            steering_by_visit = profile.offsets(
                args.strength, visits, scaling=args.scaling
            )
        except (OSError, ValueError, KeyError) as error:
            parser.error(str(error))

    inkling2.install()
    install_vendored()
    model, tokenizer = load(MODEL_ID)
    tokenizer.add_eos_token("<|end_message|>")
    sampler = make_sampler(temp=0.0)
    steered_model = SteeredModel(model, steering_by_visit=steering_by_visit)

    if args.prompt is not None:
        reply(
            steered_model, tokenizer, [{"role": "user", "content": args.prompt}],
            sampler, args.max_tokens,
        )
        return

    messages = []
    print("Interactive Inkling chat. Press Ctrl-D to exit.")
    while True:
        try:
            user_message = input("You: ")
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user_message.strip():
            continue
        messages.append({"role": "user", "content": user_message})
        print("Inkling: ", end="", flush=True)
        answer = reply(steered_model, tokenizer, messages, sampler, args.max_tokens)
        messages.append({"role": "assistant", "content": answer})


if __name__ == "__main__":
    main()
