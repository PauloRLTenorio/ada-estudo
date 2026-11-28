import numpy as np
import streamlit as st
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from core import ml
from core.lesson import Card, Lesson, Q

CARDS = [
    Card("Diga-me com quem andas",
         "O **KNN** (K-vizinhos mais próximos) parte de uma ideia simples: **coisas parecidas estão próximas**. "
         "Para classificar um exemplo novo, ele olha para os **k** exemplos mais próximos já conhecidos e decide pelo voto da maioria."),
    Card("Como funciona, passo a passo",
         "1. Escolha **k** e uma **medida de distância**.\n2. Calcule a distância do exemplo novo a **todos** os exemplos de treino.\n"
         "3. Pegue os **k** mais próximos.\n4. **Classificação**: vote. **Regressão**: tire a média (ou a média ponderada) dos alvos.\n\n"
         "Não existe fase de “treino” de verdade: o modelo **guarda os dados** e deixa o trabalho para a hora de prever — por isso é chamado de algoritmo **preguiçoso (lazy)** e **não paramétrico**."),
    Card("O papel do k",
         "- **k pequeno** (1, 3): fronteira recortada, segue cada ponto, inclusive o ruído → **variância alta**, risco de overfitting.\n"
         "- **k grande**: fronteira suave, mas pode “borrar” padrões finos → **viés alto**, risco de underfitting.\n\n"
         "Escolha **k** por validação cruzada, olhando a curva de erro × k. Em classificação binária, prefira k **ímpar** para evitar empates.",
         destaque="k é o botão do trade-off viés × variância do KNN."),
    Card("Distâncias",
         "A mais usada é a **euclidiana** (linha reta). Outras: **Manhattan** (soma das diferenças absolutas, como andar em quarteirões), "
         "**Minkowski** (a família que generaliza as duas), **Chebyshev**, **cosseno** (compara ângulos, útil em texto) e **Hamming** (para categorias).",
         tipo="formula"),
    Card("Escala é obrigatória",
         "Como tudo depende de distância, uma variável com valores enormes **domina** a conta e as outras viram figurantes. "
         "Sempre **padronize ou normalize** antes (dentro do pipeline). Variáveis categóricas pedem codificação (One-Hot) antes.",
         tipo="cuidado"),
    Card("Maldição da dimensionalidade",
         "Em muitas dimensões, as distâncias entre pontos ficam todas parecidas e “vizinho próximo” perde o sentido. "
         "O KNN sofre com **muitas variáveis** e com **muitos dados** (cada previsão compara com todos). Reduza variáveis, use PCA ou escolha outro modelo.",
         tipo="cuidado"),
    Card("Resumo e um primo: Naive Bayes",
         "**Vantagens**: simples, sem treino, serve para classificação e regressão, adapta-se a fronteiras irregulares.\n"
         "**Desvantagens**: lento para prever com muitos dados, sensível a escala e a ruído, sofre em alta dimensão.\n\n"
         "Um parente do KNN é o **Naive Bayes**: usa o teorema de Bayes assumindo (ingenuamente) que as variáveis são independentes dada a classe. "
         "É muito rápido e funciona bem em texto. No laboratório, compare as regiões de decisão dos três.", tipo="dica"),
]


def lab():
    t1, t2, t3 = st.tabs(["🗺️ Fronteira do KNN", "📉 Escolhendo k", "🥊 KNN × Logística × Naive Bayes"])
    with t1:
        a, b, c, d = st.columns(4)
        nome = a.selectbox("Dados", ml.DATASETS_2D, index=0, key="t110d")
        k = b.slider("k", 1, 51, 5, 2, key="t110k")
        dist = c.selectbox("Distância", ["euclidean", "manhattan", "chebyshev"], key="t110dist")
        peso = d.selectbox("Voto", ["uniform", "distance"], key="t110w")
        esticar = st.checkbox("Esticar a variável 2 por 30× (simula escalas diferentes)", key="t110e")
        padron = st.checkbox("Padronizar antes (StandardScaler)", value=False, key="t110s")
        X, y = ml.dados2d(nome, 300, .3)
        Xo = X.copy()
        if esticar:
            Xo[:, 1] = Xo[:, 1] * 30
        Xt, Xe, yt, ye = train_test_split(Xo, y, test_size=.3, stratify=y, random_state=1)
        m = KNeighborsClassifier(k, metric=dist, weights=peso)
        modelo = make_pipeline(StandardScaler(), m) if padron else m
        modelo.fit(Xt, yt)
        f, ax = ml.fig(6.6, 4.4)
        ml.fronteira(ax, modelo, Xo, y, titulo=f"KNN k={k} — acurácia no teste {modelo.score(Xe, ye):.0%}")
        ml.mostrar(f)
        st.caption("k=1 desenha ilhas em volta de cada ponto (overfitting); k grande suaviza. Ligue o “esticar” sem padronizar e veja a fronteira "
                   "degenerar em faixas, com a variável 2 dominando as distâncias, e a acurácia cair (ex.: de 89% para 80% em Luas). Padronize e ela se recupera.")
    with t2:
        a, b = st.columns(2)
        nome = a.selectbox("Dados", ml.DATASETS_2D, index=0, key="t110d2")
        kmax = b.slider("k máximo", 15, 80, 40, 5, key="t110km")
        X, y = ml.dados2d(nome, 400, .4)
        ks = list(range(1, kmax + 1, 2))
        Xt, Xe, yt, ye = train_test_split(X, y, test_size=.3, stratify=y, random_state=0)
        tr, cv = [], []
        for kk in ks:
            mm = KNeighborsClassifier(kk).fit(Xt, yt)
            tr.append(1 - mm.score(Xt, yt))
            cv.append(1 - cross_val_score(KNeighborsClassifier(kk), Xt, yt, cv=5).mean())
        melhor = ks[int(np.argmin(cv))]
        f, ax = ml.fig(7, 3.8)
        ax.plot(ks, tr, color=ml.VERDE, lw=2, marker="o", ms=3, label="erro no treino")
        ax.plot(ks, cv, color=ml.ROSA, lw=2, marker="o", ms=3, label="erro (validação cruzada)")
        ax.axvline(melhor, color=ml.AMBAR, lw=2, alpha=.7); ax.set_xlabel("k (vizinhos)"); ax.set_ylabel("taxa de erro"); ax.legend()
        ml.mostrar(f)
        st.success(f"Melhor k pela validação cruzada: **{melhor}**. Com k=1 o erro de treino é zero (o ponto é vizinho de si mesmo) — "
                   "por isso treino sozinho nunca escolhe k.")
    with t3:
        nome = st.selectbox("Dados", ml.DATASETS_2D, index=4, key="t110d3")
        X, y = ml.dados2d(nome, 300, .35)
        Xt, Xe, yt, ye = train_test_split(X, y, test_size=.3, stratify=y, random_state=1)
        modelos = [("Regressão logística", LogisticRegression()), ("KNN (k=7)", KNeighborsClassifier(7)), ("Naive Bayes gaussiano", GaussianNB())]
        f, axs = ml.plt.subplots(1, 3, figsize=(11.5, 3.8))
        for ax, (n_, mo) in zip(axs, modelos):
            mo.fit(Xt, yt)
            ml.fronteira(ax, mo, X, y, titulo=f"{n_}\nteste {mo.score(Xe, ye):.0%}")
        ml.mostrar(f)
        st.caption("Cada modelo tem um **viés**: a logística só traça uma **reta**, então falha em Círculos e XOR (~50%); o Naive Bayes gaussiano usa uma variância por classe e "
                   "consegue uma fronteira curva (acerta Círculos), mas também falha no XOR; o KNN se adapta ao formato local e vai bem em todos. "
                   "Em Linear e Blocos os três empatam. Dica: o padrão aqui é o XOR.")


LESSON = Lesson(
    id="knn", trilha="t1", num=10, parte="Parte 4 · Modelos clássicos",
    titulo="KNN: aprender com os vizinhos",
    ideia="Classificar um exemplo novo olhando para os mais parecidos que você já conhece.",
    duracao="16 min", cards=CARDS, lab=lab, lab_titulo="Laboratório",
    quiz=[
        Q("Com k = 1, o erro de treino do KNN é…", ["Alto", "Zero (ele é vizinho de si mesmo)", "Igual ao teste", "Indefinido"], 1,
          "Cada ponto de treino tem a si próprio como vizinho mais próximo — por isso k=1 sempre acerta o treino."),
        Q("Um k muito grande tende a causar…", ["Overfitting", "Underfitting (fronteira muito suave)", "Escala errada", "Mais classes"], 1,
          "Com muitos vizinhos o voto fica genérico e perde os detalhes."),
        Q("Por que padronizar antes do KNN?", ["Porque é exigido pelo sklearn", "Porque variáveis de maior escala dominam a distância",
                                               "Para reduzir o k", "Para remover outliers"], 1, "A distância soma contribuições; escalas grandes dominam a soma."),
        Q("KNN é chamado de ‘lazy’ porque…",
          ["Roda devagar sempre", "Não constrói um modelo no treino: guarda os dados e calcula na hora de prever", "Ignora variáveis", "Usa poucas amostras"], 1,
          "Todo o trabalho acontece na predição."),
    ],
    codigo='''
from sklearn.datasets import make_moons
from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = make_moons(400, noise=0.3, random_state=0)

pipe = make_pipeline(StandardScaler(), KNeighborsClassifier())
grade = {"kneighborsclassifier__n_neighbors": range(1, 40, 2),
         "kneighborsclassifier__weights": ["uniform", "distance"]}
busca = GridSearchCV(pipe, grade, cv=5).fit(X, y)
print("melhores parâmetros:", busca.best_params_)
print("acurácia (CV):", round(busca.best_score_, 3))
''',
)
