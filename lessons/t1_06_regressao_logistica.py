import numpy as np
import streamlit as st
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from core import ml
from core.lesson import Card, Lesson, Q

CARDS = [
    Card("De número para categoria",
         "A **regressão logística** serve para **classificar**, apesar do nome. Em vez de prever um valor qualquer, ela estima a "
         "**probabilidade** de um exemplo pertencer à classe positiva (por exemplo, “vai cancelar”, “é fraude”).\n\n"
         "Por que não usar a reta da regressão linear? Porque a reta passa de 1 e fica abaixo de 0 — e probabilidade não faz isso."),
    Card("A função logística (sigmoide)",
         "A ideia é calcular uma combinação linear $z=\\beta_0+\\beta_1x_1+\\dots$ e **espremê-la** entre 0 e 1:\n\n"
         "$$p=\\sigma(z)=\\frac{1}{1+e^{-z}}$$\n\n"
         "$z$ muito positivo → $p$ perto de 1; $z$ muito negativo → $p$ perto de 0; $z=0$ → $p=0{,}5$. "
         "A fronteira entre as classes é justamente onde $z=0$ — uma reta (ou plano) no espaço das variáveis.", tipo="formula"),
    Card("Probabilidade vira decisão: o limiar",
         "O modelo entrega probabilidades; **você** decide o corte (limiar). O padrão é 0,5, mas ele pode (e muitas vezes deve) mudar:\n\n"
         "- Detectar fraude ou doença → limiar **menor**: aceita mais alarmes falsos para não perder casos.\n"
         "- Aprovar crédito caro → limiar **maior**: só age quando tem muita certeza.\n\n"
         "Essa escolha é de negócio, e as métricas da próxima parada ajudam a fazê-la.",
         destaque="O limiar não muda o modelo — muda o que você faz com as probabilidades."),
    Card("Como ele aprende: log loss",
         "A função de custo é a **entropia cruzada (log loss)**: pune forte quando o modelo está confiante e errado.\n\n"
         "$$J=-\\frac{1}{n}\\sum_i \\big[y_i\\log p_i+(1-y_i)\\log(1-p_i)\\big]$$\n\n"
         "Não há fórmula fechada: ela é minimizada por métodos iterativos (como o gradiente descendente).", tipo="formula"),
    Card("Lendo os coeficientes",
         "Cada coeficiente $\\beta_j$ mexe no **log das chances** (log-odds). Elevando a $e$, $e^{\\beta_j}$ é o **fator multiplicativo das chances** "
         "quando $x_j$ sobe uma unidade (mantendo o resto). Com variáveis padronizadas, o tamanho de $|\\beta_j|$ indica a importância relativa."),
    Card("Tipos e hiperparâmetros",
         "- **Binária**: duas classes. **Multinomial**: várias classes (softmax). **Ordinal**: classes com ordem natural.\n"
         "- O parâmetro **`C`** do scikit-learn é o **inverso** da força da regularização: `C` pequeno = regularização forte = modelo mais simples.\n\n"
         "Aplicações clássicas: risco de crédito, churn, diagnóstico, filtro de spam.", tipo="dica"),
]


def lab():
    t1, t2 = st.tabs(["🗺️ Mapa de probabilidades", "〰️ A sigmoide"])
    with t1:
        a, b, c = st.columns(3)
        nome = a.selectbox("Dados", ["Blocos", "Linear", "Luas"], key="t106d")
        C = b.select_slider("C (inverso da regularização)", [0.001, 0.01, 0.1, 1, 10, 100], value=1, key="t106c")
        lim = c.slider("Limiar de decisão", 0.05, 0.95, 0.5, 0.05, key="t106l")
        X, y = ml.dados2d(nome, 300, .35)
        Xt, Xe, yt, ye = train_test_split(X, y, test_size=.3, random_state=1, stratify=y)
        m = LogisticRegression(C=C).fit(Xt, yt)
        gx, gy = ml.malha(X, .04)
        P = m.predict_proba(np.c_[gx.ravel(), gy.ravel()])[:, 1].reshape(gx.shape)
        f, ax = ml.fig(7, 4.4)
        cs = ax.contourf(gx, gy, P, levels=np.linspace(0, 1, 11), cmap="BrBG_r", alpha=.55)
        ax.contour(gx, gy, P, levels=[lim], colors="#1d2b2a", linewidths=2.4)
        for k in (0, 1):
            ax.scatter(Xe[ye == k, 0], Xe[ye == k, 1], s=28, color=ml.CLASSES[k], edgecolor="white", label=f"teste classe {k}")
        f.colorbar(cs, ax=ax, label="P(classe 1)"); ax.legend(loc="lower right"); ax.grid(False)
        ml.mostrar(f)
        pred = (m.predict_proba(Xe)[:, 1] >= lim).astype(int)
        k1, k2, k3 = st.columns(3)
        k1.metric("Acurácia no teste", f"{(pred == ye).mean():.0%}")
        k2.metric("Classe 1 prevista", f"{pred.sum()} de {len(ye)}")
        k3.metric("Coeficientes", f"{m.coef_[0][0]:.2f} , {m.coef_[0][1]:.2f}")
        st.caption("A linha preta é onde P = limiar. Mexa no limiar e veja a fronteira andar; com `C` pequeno o modelo fica mais cauteloso (cores mais suaves).")
    with t2:
        c1, c2 = st.columns(2)
        w = c1.slider("Peso (β1)", -4.0, 4.0, 1.5, 0.1, key="t106w")
        b0 = c2.slider("Viés (β0)", -4.0, 4.0, 0.0, 0.1, key="t106b")
        z = np.linspace(-6, 6, 300) / 1
        x = np.linspace(-6, 6, 300)
        p = 1 / (1 + np.exp(-(b0 + w * x)))
        f, ax = ml.fig(7, 3.6)
        ax.plot(x, p, color=ml.AMBAR, lw=3); ax.axhline(.5, color=ml.CINZA, ls="--")
        if abs(w) > 1e-6:
            ax.axvline(-b0 / w, color=ml.VERDE, lw=1.6, ls=":", label=f"x onde P=0,5 → {-b0 / w:.2f}")
            ax.legend()
        ax.set_xlabel("x"); ax.set_ylabel("P(y=1)"); ax.set_ylim(-.02, 1.02)
        ml.mostrar(f)
        st.caption("Peso grande → transição abrupta (modelo “seguro”). Peso perto de 0 → probabilidades tímidas. O viés desloca a curva.")


LESSON = Lesson(
    id="regressao-logistica", trilha="t1", num=6, parte="Parte 3 · Classificação e métricas",
    titulo="Regressão logística",
    ideia="Transformar uma conta linear em probabilidade e a probabilidade em decisão.",
    duracao="15 min", cards=CARDS, lab=lab, lab_titulo="Laboratório",
    quiz=[
        Q("Qual é a saída da função sigmoide?", ["Qualquer número real", "Um valor entre 0 e 1", "Um inteiro", "Sempre 0 ou 1"], 1,
          "σ(z) transforma qualquer z real em um número entre 0 e 1, interpretável como probabilidade."),
        Q("Em um detector de fraude, você prefere capturar mais casos mesmo com mais alarmes falsos. O que faz com o limiar?",
          ["Aumenta para 0,9", "Diminui (ex.: 0,2)", "Mantém sempre 0,5", "Remove o limiar"], 1,
          "Limiar menor classifica mais exemplos como positivos: mais casos capturados, mais falsos alarmes."),
        Q("No scikit-learn, um valor PEQUENO de `C` significa…",
          ["Regularização fraca", "Regularização forte", "Sem regularização", "Mais classes"], 1, "`C` é o inverso da força da regularização."),
        Q("A regressão logística é usada principalmente para…",
          ["Regressão (prever números)", "Classificação", "Clusterização", "Redução de dimensão"], 1, "Apesar do nome, é um classificador."),
    ],
    codigo='''
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

X, y = make_classification(500, n_features=2, n_redundant=0, n_informative=2, random_state=0)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, stratify=y, random_state=0)

m = LogisticRegression(C=1.0).fit(X_tr, y_tr)
proba = m.predict_proba(X_te)[:, 1]          # P(classe 1)
pred_05 = (proba >= 0.5).astype(int)          # limiar padrão
pred_03 = (proba >= 0.3).astype(int)          # limiar mais sensível
print("coeficientes:", m.coef_, "intercepto:", m.intercept_)
print("positivos @0.5:", pred_05.sum(), " @0.3:", pred_03.sum())
''',
)
