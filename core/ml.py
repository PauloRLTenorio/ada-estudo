"""Ferramentas compartilhadas pelos laboratórios: dados, gráficos e uma rede neural em numpy."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from matplotlib.colors import ListedColormap
from sklearn.datasets import make_blobs, make_circles, make_classification, make_moons

VERDE, AMBAR, ROSA, AZUL, CINZA = "#0f766e", "#d97706", "#be185d", "#1d4ed8", "#6b7570"
CLASSES = [VERDE, AMBAR, ROSA, AZUL]
FUNDO = "#fffdf8"

plt.rcParams.update({
    "figure.facecolor": FUNDO, "axes.facecolor": FUNDO, "axes.edgecolor": "#b9ad92",
    "axes.labelcolor": "#1d2b2a", "xtick.color": "#4b5754", "ytick.color": "#4b5754",
    "axes.grid": True, "grid.color": "#e8e0cc", "grid.linewidth": .7, "axes.spines.top": False,
    "axes.spines.right": False, "font.size": 10, "axes.titleweight": "bold", "axes.titlesize": 11,
})


def fig(w=6.2, h=4.2, **kw):
    f, ax = plt.subplots(figsize=(w, h), **kw)
    return f, ax


def mostrar(f):
    st.pyplot(f, clear_figure=True, width="stretch")
    plt.close(f)


# ---------------------------------------------------------------- dados sintéticos (cache)
@st.cache_data(show_spinner=False)
def dados2d(nome: str, n: int = 300, ruido: float = 0.25, seed: int = 7):
    if nome == "Luas":
        X, y = make_moons(n, noise=ruido, random_state=seed)
    elif nome == "Círculos":
        X, y = make_circles(n, noise=ruido * .6, factor=.45, random_state=seed)
    elif nome == "Blocos":
        X, y = make_blobs(n, centers=[(-1.6, -1), (1.6, 1.2)], cluster_std=1 + ruido * 2, random_state=seed)
    elif nome == "Linear":
        X, y = make_classification(n, n_features=2, n_redundant=0, n_informative=2, n_clusters_per_class=1,
                                   class_sep=1.2, flip_y=ruido * .2, random_state=seed)
    else:  # XOR
        rng = np.random.default_rng(seed)
        X = rng.uniform(-1.5, 1.5, (n, 2))
        y = ((X[:, 0] * X[:, 1]) > 0).astype(int)
        X = X + rng.normal(0, ruido * .4, X.shape)
    return X, y


DATASETS_2D = ["Luas", "Círculos", "Blocos", "Linear", "XOR"]


def malha(X, passo=0.03, margem=.6):
    x0, x1 = X[:, 0].min() - margem, X[:, 0].max() + margem
    y0, y1 = X[:, 1].min() - margem, X[:, 1].max() + margem
    gx, gy = np.meshgrid(np.arange(x0, x1, passo), np.arange(y0, y1, passo))
    return gx, gy


def fronteira(ax, modelo, X, y, passo=None, pontos=True, alpha=.28, marcar=None, titulo=None):
    """Desenha a região de decisão de um classificador sklearn (ou qualquer objeto com .predict)."""
    passo = passo or max((X.max() - X.min()) / 140, 0.015)
    gx, gy = malha(X, passo)
    Z = modelo.predict(np.c_[gx.ravel(), gy.ravel()]).reshape(gx.shape)
    k = int(max(y.max(), Z.max())) + 1
    ax.contourf(gx, gy, Z, levels=np.arange(-.5, k + .5, 1), colors=CLASSES[:k], alpha=alpha)
    if pontos:
        for c in range(k):
            m = y == c
            ax.scatter(X[m, 0], X[m, 1], s=22, color=CLASSES[c], edgecolor="white", linewidth=.6, label=f"classe {c}")
    if marcar is not None:
        ax.scatter(X[marcar, 0], X[marcar, 1], s=120, facecolors="none", edgecolors="#1d2b2a", linewidths=1.4)
    ax.set_xlim(gx.min(), gx.max()); ax.set_ylim(gy.min(), gy.max())
    ax.grid(False)
    if titulo:
        ax.set_title(titulo)


def matriz_confusao(ax, cm, rotulos=("Negativo", "Positivo")):
    ax.imshow(cm, cmap="BuGn")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, str(int(v)), ha="center", va="center", fontsize=14, fontweight="bold",
                color="white" if v > cm.max() * .55 else "#1d2b2a")
    ax.set_xticks(range(len(rotulos))); ax.set_yticks(range(len(rotulos)))
    ax.set_xticklabels([f"prev. {r}" for r in rotulos]); ax.set_yticklabels([f"real {r}" for r in rotulos])
    ax.grid(False)


# ---------------------------------------------------------------- rede neural pequena (numpy)
class RedeNumpy:
    """MLP de 1 camada oculta para classificação binária, feita em numpy para ficar didática.

    Suporta ativação (tanh/relu/sigmoid), L2, dropout, mini-batches e registro das perdas por época.
    """

    def __init__(self, n_in=2, n_ocultos=6, ativ="tanh", lr=0.1, l2=0.0, dropout=0.0, seed=0):
        r = np.random.default_rng(seed)
        self.W1 = r.normal(0, 1 / np.sqrt(n_in), (n_in, n_ocultos)); self.b1 = np.zeros(n_ocultos)
        self.W2 = r.normal(0, 1 / np.sqrt(n_ocultos), (n_ocultos, 1)); self.b2 = np.zeros(1)
        self.ativ, self.lr, self.l2, self.dropout = ativ, lr, l2, dropout
        self.rng = np.random.default_rng(seed + 1)
        self.hist_treino: list[float] = []; self.hist_val: list[float] = []

    def _f(self, z):
        if self.ativ == "relu":
            return np.maximum(0, z)
        if self.ativ == "sigmoid":
            return 1 / (1 + np.exp(-z))
        return np.tanh(z)

    def _df(self, a, z):
        if self.ativ == "relu":
            return (z > 0).astype(float)
        if self.ativ == "sigmoid":
            return a * (1 - a)
        return 1 - a ** 2

    def prever_proba(self, X, treino=False):
        z1 = X @ self.W1 + self.b1; a1 = self._f(z1)
        mask = None
        if treino and self.dropout > 0:
            mask = (self.rng.random(a1.shape) > self.dropout) / (1 - self.dropout)
            a1 = a1 * mask
        z2 = a1 @ self.W2 + self.b2
        p = 1 / (1 + np.exp(-np.clip(z2, -30, 30)))
        return p.ravel(), (z1, a1, mask)

    def predict(self, X):
        return (self.prever_proba(X)[0] >= .5).astype(int)

    @staticmethod
    def perda(p, y):
        p = np.clip(p, 1e-9, 1 - 1e-9)
        return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))

    def epoca(self, X, y, Xv=None, yv=None, batch=32):
        idx = self.rng.permutation(len(X))
        for i in range(0, len(X), batch):
            b = idx[i:i + batch]; xb, yb = X[b], y[b]
            p, (z1, a1, mask) = self.prever_proba(xb, treino=True)
            dz2 = (p - yb)[:, None] / len(b)
            dW2 = a1.T @ dz2 + self.l2 * self.W2; db2 = dz2.sum(0)
            da1 = dz2 @ self.W2.T
            if mask is not None:
                da1 = da1 * mask
            a_sem = self._f(z1)
            dz1 = da1 * self._df(a_sem, z1)
            dW1 = xb.T @ dz1 + self.l2 * self.W1; db1 = dz1.sum(0)
            self.W1 -= self.lr * dW1; self.b1 -= self.lr * db1
            self.W2 -= self.lr * dW2; self.b2 -= self.lr * db2
        self.hist_treino.append(self.perda(self.prever_proba(X)[0], y))
        if Xv is not None:
            self.hist_val.append(self.perda(self.prever_proba(Xv)[0], yv))

    def treinar(self, X, y, epocas=100, Xv=None, yv=None, batch=32):
        for _ in range(epocas):
            self.epoca(X, y, Xv, yv, batch)
        return self
