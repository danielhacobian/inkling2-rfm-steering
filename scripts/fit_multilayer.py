import numpy as np

from scripts.fit_response_language import DATA_DIR, fit_direction


def main():
    with np.load(DATA_DIR / "multilayer_response_language_train.npz") as data:
        X_train = data["X_train"]
        y_train = data["y_train"]
        visit_ids = data["visit_ids"]
        layer_ids = data["layer_ids"]

    directions = []
    for column, visit in enumerate(visit_ids):
        print(f"Fitting visit {visit}", flush=True)
        directions.append(fit_direction(X_train[:, column, :], y_train))
    directions = np.stack(directions)
    activation_norms = np.median(np.linalg.norm(X_train, axis=-1), axis=0)

    print(directions.shape)
    print("Direction norms:", np.linalg.norm(directions, axis=1))
    print("Median activation norms:", activation_norms)
    np.savez(
        DATA_DIR / "multilayer_response_language_directions.npz",
        directions=directions,
        visit_ids=visit_ids,
        layer_ids=layer_ids,
        activation_norms=activation_norms,
    )


if __name__ == "__main__":
    main()

