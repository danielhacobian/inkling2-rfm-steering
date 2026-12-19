"""Load RFM directions and bind them to an ordinary Inkling generation call."""

from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx import nn


DATA_DIR = Path(__file__).resolve().parents[1] / "data"
CONCEPT_FILES = {
    "spanish": "multilayer_response_language_directions.npz",
    "spanish-layer20": "layer20_response_language_direction.npy",
    "spanish-legacy": "layer20_direction.npy",
    "spanish-prompt-rfm": "layer20_direction_rfm.npy",
}
# Selected on the validation prompts, including a check for repetitive output.
SPANISH_VISITS = (11, 23, 35, 44, 47)
SPANISH_STRENGTH = 45.0


@dataclass(frozen=True)
class DirectionSet:
    visit_ids: tuple[int, ...]
    directions: np.ndarray
    activation_norms: np.ndarray | None = None

    def offsets(self, strength, visits=None, *, scaling="relative"):
        """Build scaled MLX vectors for selected visits."""
        strength = float(strength)
        if not np.isfinite(strength):
            raise ValueError("Steering strength must be finite.")
        if scaling not in ("relative", "uniform"):
            raise ValueError("Scaling must be relative or uniform.")

        visits = self.visit_ids if visits is None else tuple(visits)
        if not visits or len(set(visits)) != len(visits):
            raise ValueError("Select at least one unique visit.")
        missing = set(visits) - set(self.visit_ids)
        if missing:
            raise ValueError(f"No fitted direction for visits {sorted(missing)}.")
        if strength == 0:
            return None

        columns = [self.visit_ids.index(visit) for visit in visits]
        factors = np.ones(len(columns), dtype=np.float64)
        if scaling == "relative" and self.activation_norms is not None:
            reference = (
                self.activation_norms[self.visit_ids.index(44)]
                if 44 in self.visit_ids
                else np.median(self.activation_norms)
            )
            factors = self.activation_norms[columns] / reference
        # Keep the total squared relative perturbation budget comparable as
        # more visits are enabled.
        with np.errstate(over="ignore", invalid="ignore"):
            factors *= strength / np.sqrt(len(columns))
        offsets = {}
        for visit, column, factor in zip(visits, columns, factors):
            with np.errstate(over="ignore", invalid="ignore"):
                offset = np.asarray(self.directions[column] * factor, dtype=np.float32)
            if not np.isfinite(offset).all():
                raise ValueError(f"Steering strength overflows at visit {visit}.")
            offsets[visit] = mx.array(offset)
        return offsets


def load_direction_set(path):
    path = Path(path)
    if path.suffix == ".npy":
        direction = np.load(path, allow_pickle=False)
        if direction.ndim != 1:
            raise ValueError("A single-layer .npy direction must be a vector.")
        directions = direction[None, :]
        visit_ids = np.array([44])
        norms = None
    elif path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as data:
            directions = data["directions"]
            visit_ids = data["visit_ids"]
            norms = data["activation_norms"] if "activation_norms" in data else None
    else:
        raise ValueError("Direction files must use .npy or .npz.")

    if (
        visit_ids.ndim != 1
        or not np.issubdtype(visit_ids.dtype, np.integer)
        or len(visit_ids) == 0
        or len(np.unique(visit_ids)) != len(visit_ids)
        or np.any(visit_ids < 0)
        or directions.ndim != 2
        or directions.shape[0] != len(visit_ids)
        or not np.isrealobj(directions)
        or not np.issubdtype(directions.dtype, np.number)
        or not np.isfinite(directions).all()
        or not np.allclose(np.linalg.norm(directions, axis=1), 1.0, atol=1e-4)
    ):
        raise ValueError("Expected one finite unit direction per unique visit ID.")
    if norms is not None and (
        norms.shape != visit_ids.shape
        or not np.isrealobj(norms)
        or not np.issubdtype(norms.dtype, np.number)
        or not np.isfinite(norms).all()
        or np.any(norms <= 0)
    ):
        raise ValueError("Activation norms must be finite and positive for every visit.")

    return DirectionSet(tuple(int(v) for v in visit_ids), directions, norms)


class SteeredModel(nn.Module):
    def __init__(self, model, steering=None, *, steering_by_visit=None):
        super().__init__()
        self.model = model
        # Offsets are per-request controls, rather than model parameters.
        object.__setattr__(self, "steering", steering)
        object.__setattr__(self, "steering_by_visit", steering_by_visit)

    def make_cache(self):
        return self.model.make_cache()

    def __call__(self, inputs, cache=None, input_embeddings=None):
        return self.model(
            inputs,
            cache=cache,
            input_embeddings=input_embeddings,
            steering=self.steering,
            steering_by_visit=self.steering_by_visit,
        )
