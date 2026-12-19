import mlx.core as mx
from optiq.models import install_vendored
from mlx_lm import load, generate

install_vendored()

MODEL_ID = "mlx-community/Inkling-2-Mini-OptiQ-4bit"

print("Loading model...")

model, tokenizer = load(MODEL_ID)

print("Model loaded successfully!")
print("Device:", mx.default_device())

messages = [
    {
        "role": "user",
        "content": "Explain how looped transformers work."
    }
]

prompt = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True
)

response = generate(
    model,
    tokenizer,
    prompt=prompt,
    max_tokens=128,
    verbose=True
)

print("\nPeak memory:", mx.get_peak_memory() / 1e9, "GB")