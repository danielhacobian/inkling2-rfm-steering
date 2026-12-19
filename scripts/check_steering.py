import inkling2
import mlx.core as mx
import numpy as np
from mlx_lm import load
from optiq.models import install_vendored


MODEL_ID = "mlx-community/Inkling-2-Mini-OptiQ-4bit"
PROMPT = "Hello World"
STRENGTH = 15.0
TOLERANCE = 0.1


def capture_last_token(lm, inputs, *, steering=None):
    vectors = []

    def capture(vector):
        vectors.append(np.array(vector.astype(mx.float32)))

    lm(inputs, capture=capture, steering=steering)
    if len(vectors) != 1:
        raise RuntimeError(f"Expected one layer-20 capture, got {len(vectors)}.")
    return vectors[0]


def main():
    direction = np.load("data/layer20_direction.npy").astype(np.float32)
    if direction.ndim != 1 or not np.isclose(np.linalg.norm(direction), 1.0):
        raise ValueError("Expected a one-dimensional steering vector of norm 1.")

    inkling2.install()
    install_vendored()
    model, tokenizer = load(MODEL_ID)
    lm = model.model.language_model
    inputs = mx.array([tokenizer.encode(PROMPT)])

    baseline = capture_last_token(lm, inputs)
    steered = capture_last_token(lm, inputs, steering=mx.array(STRENGTH * direction))
    shift = float((steered - baseline) @ direction)

    print(f"Baseline projection: {baseline @ direction:+.4f}")
    print(f"Steered projection:  {steered @ direction:+.4f}")
    print(f"Projection shift:    {shift:+.4f} (expected {STRENGTH:+.1f})")
    if not np.isclose(shift, STRENGTH, rtol=0, atol=TOLERANCE):
        raise RuntimeError(f"Projection shift was outside ±{TOLERANCE} of {STRENGTH}.")


if __name__ == "__main__":
    main()
