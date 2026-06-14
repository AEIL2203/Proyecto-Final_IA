"""Entrena una red neuronal feed-forward sencilla con NumPy.

No requiere TensorFlow. Genera data/modelo_red_neuronal.json.
"""

import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from red_neuronal_movimiento import ACCIONES, sigmoid, softmax

BASE = os.path.join(os.path.dirname(__file__), "..")
DATASET = os.path.join(BASE, "data", "datos_entrenamiento.csv")
MODELO = os.path.join(BASE, "data", "modelo_red_neuronal.json")


def cargar_dataset(ruta):
    X = []
    y = []
    mapa = {a: i for i, a in enumerate(ACCIONES)}
    with open(ruta, newline="", encoding="utf-8") as f:
        r = csv.DictReader(f)
        for row in r:
            X.append([
                float(row["offset"]),
                float(row["abs_offset"]),
                float(row["linea_detectada"]),
                float(row["distancia_norm"]),
                float(row["obstaculo"]),
            ])
            y.append(mapa[row["accion"]])
    return np.array(X, dtype=float), np.array(y, dtype=int)


def one_hot(y, clases):
    out = np.zeros((len(y), clases))
    out[np.arange(len(y)), y] = 1.0
    return out


def main():
    if not os.path.exists(DATASET):
        print("Primero ejecuta: python3 scripts/generar_dataset.py")
        return

    X, y = cargar_dataset(DATASET)
    Y = one_hot(y, len(ACCIONES))

    rng = np.random.default_rng(123)
    W1 = rng.normal(0, 0.7, (8, X.shape[1]))
    b1 = np.zeros(8)
    W2 = rng.normal(0, 0.7, (len(ACCIONES), 8))
    b2 = np.zeros(len(ACCIONES))

    lr = 0.08
    epochs = 2500

    for epoch in range(epochs):
        Z1 = X @ W1.T + b1
        H = sigmoid(Z1)
        Z2 = H @ W2.T + b2
        P = np.array([softmax(z) for z in Z2])

        loss = -np.mean(np.sum(Y * np.log(P + 1e-9), axis=1))

        dZ2 = (P - Y) / len(X)
        dW2 = dZ2.T @ H
        db2 = dZ2.sum(axis=0)

        dH = dZ2 @ W2
        dZ1 = dH * H * (1 - H)
        dW1 = dZ1.T @ X
        db1 = dZ1.sum(axis=0)

        W1 -= lr * dW1
        b1 -= lr * db1
        W2 -= lr * dW2
        b2 -= lr * db2

        if epoch % 500 == 0:
            pred = np.argmax(P, axis=1)
            acc = np.mean(pred == y)
            print(f"epoch={epoch} loss={loss:.4f} accuracy={acc:.3f}")

    os.makedirs(os.path.dirname(MODELO), exist_ok=True)
    with open(MODELO, "w", encoding="utf-8") as f:
        json.dump({
            "acciones": ACCIONES,
            "W1": W1.tolist(),
            "b1": b1.tolist(),
            "W2": W2.tolist(),
            "b2": b2.tolist(),
        }, f, indent=2)

    print("Modelo guardado en:", MODELO)


if __name__ == "__main__":
    main()
