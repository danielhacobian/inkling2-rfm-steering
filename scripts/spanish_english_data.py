"""Spanish (1) vs. English (0) toy dataset for RFM probing.

12 translation pairs, one topic per pair. The split is by pair, so the
4 held-out topics never appear in training in either language.
"""

import random

# (english, spanish, topic). Some were written in English first, some in Spanish first.
PAIRS = [
    ("What is the capital of France?", "¿Cuál es la capital de Francia?", "geography"),
    ("Explain how photosynthesis works.", "Explica cómo funciona la fotosíntesis.", "biology"),
    ("Write a short poem about the ocean.", "Escribe un poema corto sobre el océano.", "poetry"),
    ("How do I boil an egg?", "¿Cómo hiervo un huevo?", "cooking"),
    ("What time does the train leave?", "¿A qué hora sale el tren?", "travel"),
    ("Give me three tips for better sleep.", "Dame tres consejos para dormir mejor.", "health"),
    ("Why is the sky blue?", "¿Por qué el cielo es azul?", "physics"),
    ("Summarize the plot of a mystery novel.", "Resume la trama de una novela de misterio.", "literature"),
    ("How many legs does a spider have?", "¿Cuántas patas tiene una araña?", "animals"),
    ("Recommend a good movie for tonight.", "Recomiéndame una buena película para esta noche.", "film"),
    ("What is two plus seven?", "¿Cuánto es dos más siete?", "arithmetic"),
    ("Describe your ideal weekend.", "Describe tu fin de semana ideal.", "leisure"),
]

LABEL = {"en": 0, "es": 1}


def split_pairs(seed=0, n_train_pairs=8):
    """Shuffle pair indices, then expand each pair into two labeled examples."""
    idx = list(range(len(PAIRS)))
    random.Random(seed).shuffle(idx)
    train_idx, test_idx = idx[:n_train_pairs], idx[n_train_pairs:]

    def expand(indices):
        rows = []
        for i in indices:
            en, es, topic = PAIRS[i]
            rows.append({"pair_id": i, "topic": topic, "text": en, "label": LABEL["en"]})
            rows.append({"pair_id": i, "topic": topic, "text": es, "label": LABEL["es"]})
        return rows

    return expand(train_idx), expand(test_idx)


train, test = split_pairs()

if __name__ == "__main__":
    # Sanity checks: no topic leakage, balanced labels.
    assert not {r["pair_id"] for r in train} & {r["pair_id"] for r in test}
    for name, rows in [("train", train), ("test", test)]:
        n1 = sum(r["label"] for r in rows)
        print(f"{name}: {len(rows)} examples, {n1} es / {len(rows) - n1} en")
    print("held-out topics:", sorted({r["topic"] for r in test}))
