from typing import Any
import numpy as np


import inkling2
import inspect
import mlx.core as mx
from mlx_lm import load
from optiq.models import install_vendored
from scripts.spanish_english_data import train

captured = []
def save_vector(vector):
    vector = vector.astype(mx.float32).tolist()
    captured.append(vector)


inkling2.install()
install_vendored()
model, tokenizer = load("mlx-community/Inkling-2-Mini-OptiQ-4bit")
lm = model.model.language_model


records = []
for row in train:
    token_ids = tokenizer.encode(row["text"])
    inputs = mx.array([token_ids])
    prev = len(captured)
    result = lm(inputs, capture = save_vector)
    assert len(captured) == prev +1
    records.append((captured[-1], row["label"], row["pair_id"]))

vectors = []
labels = []
for record in records:
    vector, label, pair_id = record
    vectors.append(vector)
    labels.append(label)
X_train = np.array(vectors, dtype = np.float32)
y_train = np.array(labels)

np.savez("data/layer20_train.npz", X_train = X_train, y_train = y_train)

