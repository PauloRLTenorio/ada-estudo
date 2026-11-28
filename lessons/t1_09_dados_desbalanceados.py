import numpy as np
import streamlit as st
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, f1_score, precision_recall_curve, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors

from core import ml
from core.lesson import Card, Lesson, Q

CARDS = [
    Card("O paradoxo da acurácia",
         "Em fraude, falha de equipamento, doença rara… a classe que importa é **rara** (1%, 0,1%). "
         "Um modelo que diz sempre “normal” acerta 99%, mas não serve para nada. "
         "Esse é o problema dos **dados desbalanceados**: o modelo aprende a favorecer a maioria."),
    Card("Primeiro: troque a régua",
         "Antes de mexer nos dados, pare de olhar só a acurácia. Use **matriz de confusão, precisão, revocação, F1, AUC-PR** e ajuste o "
         "**limiar** de decisão. Muitas vezes isso já resolve metade do problema.", tipo="dica"),
    Card("Undersampling: tirar da maioria",
         "Descarta exemplos da classe majoritária até equilibrar. É **simples e rápido**, mas joga informação fora — "
         "pode ser um desperdício quando há poucos dados."),
    Card("Oversampling: duplicar a minoria",
         "Repete exemplos da classe minoritária (com reposição) até equilibrar. Não perde dados, mas o modelo vê **os mesmos pontos várias vezes** "
         "e tende a decorá-los (overfitting).", tipo="cuidado"),
    Card("SMOTE: criar exemplos sintéticos",
         "O **SMOTE** (Synthetic Minority Oversampling Technique) fabrica exemplos novos **entre** vizinhos da minoria:\n\n"
         "1. Escolhe um ponto da minoria e um de seus $k$ vizinhos mais próximos (também da minoria).\n"
         "2. Cria um ponto novo em um lugar aleatório **no segmento** entre os dois.\n\n"
         "Preenche a região da minoria em vez de só repetir pontos.", destaque="Sintético não é real: pode criar pontos em regiões onde não deveria."),
    Card("A regra mais importante",
         "**Reamostre só o conjunto de treino.** O teste (ou cada fold de validação) deve manter a distribuição **real** — "
         "senão você avalia o modelo em um mundo que não existe. Dentro de validação cruzada, use o pipeline do `imbalanced-learn`, "
         "que aplica o SMOTE apenas no treino de cada rodada.\n\n"
         "Outra opção sem mexer nos dados: `class_weight=\"balanced\"`, que dá mais peso ao erro na minoria.",
         tipo="cuidado"),
]


def smote(X, y, k=5, seed=0):
    """SMOTE simplificado: equilibra a classe 1 (minoria) interpolando entre vizinhos."""
    rng = np.random.default_rng(seed)
    Xm = X[y == 1]; n_novos = int((y == 0).sum() - (y == 1).sum())
    if len(Xm) < 2 or n_novos <= 0:
        return X, y
    k = min(k, len(Xm) - 1)
    nn = NearestNeighbors(n_neighbors=k + 1).fit(Xm)
    _, viz = nn.kneighbors(Xm)
    i = rng.integers(0, len(Xm), n_novos)
    j = viz[i, rng.integers(1, k + 1, n_novos)]
    lam = rng.random((n_novos, 1))
    novos = Xm[i] + lam * (Xm[j] - Xm[i])
    return np.vstack([X, novos]), np.r_[y, np.ones(n_novos, dtype=int)]


def reamostrar(X, y, metodo, seed=0):
    rng = np.random.default_rng(seed)
    if metodo == "Undersampling":
        i0 = np.where(y == 0)[0]; i1 = np.where(y == 1)[0]
        keep = rng.choice(i0, len(i1), replace=False)
        idx = np.r_[keep, i1]
        return X[idx], y[idx]
    if metodo == "Oversampling (duplicar)":
        i0 = np.where(y == 0)[0]; i1 = np.where(y == 1)[0]
        extra = rng.choice(i1, len(i0) - len(i1), replace=True)
        idx = np.r_[i0, i1, extra]
        return X[idx], y[idx]
    if metodo == "SMOTE":
        return smote(X, y, seed=seed)
    return X, y


@st.cache_data(show_spinner=False)
def _dados(prev, n, sep):
    r = np.random.default_rng(3)
    n1 = max(int(n * prev), 12); n0 = n - n1
    X = np.vstack([r.normal([0, 0], 1.25, (n0, 2)), r.normal([sep, sep * .6], .9, (n1, 2))])
    y = np.r_[np.zeros(n0), np.ones(n1)].astype(int)
    return X, y


def lab():
    a, b, c, d = st.columns(4)
    prev = a.slider("% da classe rara", 1, 30, 5, key="t109p") / 100
    sep = b.slider("Separação", 1.0, 4.0, 2.2, 0.2, key="t109s")
    metodo = c.selectbox("Estratégia", ["Nenhuma", "class_weight='balanced'", "Undersampling", "Oversampling (duplicar)", "SMOTE"], index=4, key="t109m")
    lim = d.slider("Limiar", 0.05, 0.95, 0.5, 0.05, key="t109l")
    X, y = _dados(prev, 1500, sep)
    Xt, Xe, yt, ye = train_test_split(X, y, test_size=.3, stratify=y, random_state=0)
    cw = "balanced" if metodo.startswith("class_weight") else None
    Xr, yr = reamostrar(Xt, yt, metodo)
    m = LogisticRegression(class_weight=cw).fit(Xr, yr)
    prob = m.predict_proba(Xe)[:, 1]; pred = (prob >= lim).astype(int)

    f, (ax1, ax2) = ml.plt.subplots(1, 2, figsize=(10.5, 4))
    gx, gy = ml.malha(X, .05)
    Z = (m.predict_proba(np.c_[gx.ravel(), gy.ravel()])[:, 1].reshape(gx.shape) >= lim).astype(int)
    ax1.contourf(gx, gy, Z, levels=[-.5, .5, 1.5], colors=[ml.VERDE, ml.AMBAR], alpha=.22)
    ax1.scatter(Xr[yr == 0, 0], Xr[yr == 0, 1], s=10, color=ml.VERDE, alpha=.5, label=f"maioria ({(yr == 0).sum()})")
    ax1.scatter(Xr[yr == 1, 0], Xr[yr == 1, 1], s=22, color=ml.AMBAR, edgecolor="white", label=f"minoria ({(yr == 1).sum()})")
    ax1.legend(loc="upper left"); ax1.set_title("Treino após a estratégia + região de decisão"); ax1.grid(False)
    pr, rc, _ = precision_recall_curve(ye, prob)
    ax2.plot(rc, pr, color=ml.ROSA, lw=2.4)
    ax2.scatter([recall_score(ye, pred, zero_division=0)], [precision_score(ye, pred, zero_division=0)], s=130, color=ml.AMBAR, zorder=5, label="limiar atual")
    ax2.set_xlabel("revocação"); ax2.set_ylabel("precisão"); ax2.set_xlim(0, 1.02); ax2.set_ylim(0, 1.02)
    ax2.set_title(f"Curva precisão × revocação (teste) — AP {average_precision_score(ye, prob):.2f}"); ax2.legend()
    ml.mostrar(f)

    acc = (pred == ye).mean()
    k = st.columns(5)
    k[0].metric("Acurácia", f"{acc:.1%}"); k[1].metric("Precisão", f"{precision_score(ye, pred, zero_division=0):.1%}")
    k[2].metric("Revocação", f"{recall_score(ye, pred, zero_division=0):.1%}")
    k[3].metric("F1", f"{f1_score(ye, pred, zero_division=0):.2f}"); k[4].metric("AUC", f"{roc_auc_score(ye, prob):.2f}")
    if metodo == "Nenhuma" and recall_score(ye, pred, zero_division=0) < .5:
        st.warning(f"Sem estratégia, o modelo quase ignora a classe rara: acurácia de {acc:.0%}, mas a revocação é baixa. Teste as outras estratégias.")
    st.caption("A avaliação é sempre no **teste original** (desbalanceado). Compare, por estratégia: a revocação sobe, a precisão pode cair — "
               "é o trade-off que você escolhe com o limiar.")


LESSON = Lesson(
    id="desbalanceados", trilha="t1", num=9, parte="Parte 3 · Classificação e métricas",
    titulo="Dados desbalanceados: undersampling, oversampling e SMOTE",
    ideia="Quando o que importa é raro, o modelo precisa ser ensinado a prestar atenção nele.",
    duracao="15 min", cards=CARDS, lab=lab, lab_titulo="Laboratório",
    quiz=[
        Q("Por que acurácia engana em dados muito desbalanceados?",
          ["Porque é difícil de calcular", "Porque prever sempre a maioria já dá nota alta", "Porque depende do limiar",
           "Porque só vale para regressão"], 1, "Se 99% são negativos, dizer sempre “negativo” dá 99% — e revocação zero."),
        Q("Qual é uma desvantagem do undersampling?", ["Duplica exemplos", "Descarta informação da maioria", "Cria dados falsos",
                                                       "Precisa de GPU"], 1, "Ele joga exemplos fora, o que pode empobrecer o modelo."),
        Q("O SMOTE cria novos exemplos…",
          ["Copiando a minoria", "Interpolando entre vizinhos da minoria", "Removendo a maioria", "Aleatoriamente no espaço todo"], 1,
          "Cada exemplo sintético fica no segmento entre um ponto da minoria e um vizinho dele."),
        Q("Onde aplicar a reamostragem corretamente?",
          ["No conjunto inteiro, antes de dividir", "Só no treino (de cada rodada)", "Só no teste", "Em qualquer lugar"], 1,
          "O teste/validação precisa manter a distribuição real; reamostrar fora do treino causa vazamento e nota inflada."),
    ],
    codigo='''
# pip install imbalanced-learn
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline            # aplica o SMOTE SÓ no treino de cada fold
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score

X, y = make_classification(5000, weights=[0.97, 0.03], class_sep=1.0, random_state=0)

sem = LogisticRegression(max_iter=1000)
com = Pipeline([("smote", SMOTE(random_state=0)), ("clf", LogisticRegression(max_iter=1000))])
pesos = LogisticRegression(max_iter=1000, class_weight="balanced")

cv = StratifiedKFold(5, shuffle=True, random_state=0)
for nome, m in [("sem", sem), ("SMOTE", com), ("class_weight", pesos)]:
    print(nome, cross_val_score(m, X, y, cv=cv, scoring="f1").mean().round(3))
''',
)
