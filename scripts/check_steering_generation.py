import inkling2
import mlx.core as mx
import numpy as np
from mlx_lm import load, stream_generate
from mlx_lm.sample_utils import make_sampler
from optiq.models import install_vendored

from scripts.check_steering import MODEL_ID, PROMPT, STRENGTH
from scripts.steering import SteeredModel


def main():
    direction = mx.array(np.load("data/layer20_direction.npy"), dtype=mx.float32)
    inkling2.install()
    install_vendored()
    model, tokenizer = load(MODEL_ID)

    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": PROMPT}],
        tokenize=False,
        reasoning_effort="none",
    )
    # Start the assistant's visible answer and stop at the end of that message.
    prompt += "<|message_model|><|content_text|>"
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    tokenizer.add_eos_token("<|end_message|>")
    sampler = make_sampler(temp=0.0)

    print(f"Prompt: {PROMPT!r}", flush=True)
    for strength in (-STRENGTH, 0.0, STRENGTH):
        steering = strength * direction if strength else None
        steered_model = SteeredModel(model, steering)
        print(f"\nSteering {strength:+g}", flush=True)
        for response in stream_generate(
            steered_model, tokenizer, prompt_ids, max_tokens=96, sampler=sampler
        ):
            print(response.text, end="", flush=True)
        print(f"\n[{response.generation_tokens} tokens, {response.finish_reason}]", flush=True)


if __name__ == "__main__":
    main()
