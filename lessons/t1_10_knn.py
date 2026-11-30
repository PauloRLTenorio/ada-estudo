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
         "Para classificar um exemplo novo, ele olha para os **k** exemplos mais próximos que já conhece e decide pelo **voto da maioria**.\n\n"
         "Exemplo: uma fruta nova pesa 150 g e tem 7 cm. Entre as 3 frutas conhecidas mais parecidas, 2 são maçãs e 1 é pera. O KNN responde: “maçã”.",
         destaque="Quem tem vizinhos de um tipo provavelmente é daquele tipo."),
    Card("Como funciona, passo a passo",
         "1. Escolha **k** (quantos vizinhos votam) e como medir **distância**.\n"
         "2. Calcule a distância do exemplo novo a **todos** os exemplos de treino.\n"
         "3. Pegue os **k** mais próximos.\n"
         "4. **Classificação:** vote. **Regressão:** tire a média dos valores deles.\n\n"
         "Não existe uma fase de “treino” de verdade: o modelo só **guarda os dados** e deixa o trabalho para a hora de prever. "
         "Por isso é chamado de algoritmo **preguiçoso** (*lazy*)."),
    Card("O papel do k",
         "- **k pequeno** (1, 3): a fronteira fica recortada e segue cada ponto, inclusive o ruído. Variância alta, **risco de overfitting**.\n"
         "- **k grande**: a fronteira fica suave, mas “borra” detalhes. Viés alto, **risco de underfitting**.\n\n"
         "Você escolhe o **k** por validação cruzada, olhando a curva de erro contra o k. Em duas classes, prefira k **ímpar** para evitar empates.",
         destaque="O k é o botão do equilíbrio entre viés e variância no KNN (parada 4)."),
    Card("Como medir distância",
         "A mais usada é a **euclidiana**: a linha reta entre dois pontos, como uma régua. Outras:\n\n"
         "- **Manhattan:** soma as diferenças em cada coluna, como andar por quarteirões.\n"
         "- **Chebyshev:** usa só a **maior** diferença entre as colunas.\n"
         "- **Cosseno** e **Hamming**: úteis para texto e para categorias.",
         tipo="formula"),
    Card("Escala é obrigatória",
         "Como tudo depende de distância, uma coluna com valores enormes **domina** a conta, e as outras viram figurantes (a ideia da parada 5). "
         "Sempre **padronize** antes, dentro do pipeline. Colunas de categorias precisam virar números antes (codificação *One-Hot*, que vemos adiante).",
         tipo="cuidado"),
    Card("Maldição da dimensionalidade",
         "**Dimensão** é o número de colunas. Quando há **muitas colunas**, os pontos ficam todos longe uns dos outros e as distâncias ficam parecidas: "
         "“vizinho próximo” perde o sentido. Além disso, o KNN compara cada previsão com **todos** os dados de treino, então fica lento com muitos exemplos. "
         "Reduza colunas ou escolha outro modelo.",
         tipo="cuidado"),
    Card("Resumo e um primo: Naive Bayes",
         "**Vantagens do KNN:** simples, sem treino, serve para classificação e regressão, adapta-se a fronteiras de qualquer forma.\n"
         "**Desvantagens:** lento para prever com muitos dados, sensível a escala e a ruído, sofre com muitas colunas.\n\n"
         "No laboratório, você o compara com a regressão logística e com o **Naive Bayes**. Esse último calcula a probabilidade de cada classe a partir das colunas, "
         "supondo, “ingenuamente” (*naive*), que as colunas não dependem umas das outras. Isso o torna **muito rápido** e bom com texto.", tipo="dica"),
]


def lab():
    t1, t2, t3 = st.tabs(["🗺️ Fronteira do KNN", "📉 Escolhendo k", "🥊 KNN × Logística × Naive Bayes"])
    with t1:
        a, b, c, d = st.columns(4)
        nome = a.selectbox("Dados", ml.DATASETS_2D, index=0, key="t110d")
        k = b.slider("k", 1, 51, 5, 2, key="t110k", help="Quantos vizinhos votam.")
        dist = c.selectbox("Distância", ["euclidean", "manhattan", "chebyshev"], key="t110dist", help="euclidean: linha reta. manhattan: soma das diferenças (quarteirões). chebyshev: a maior diferença.")
        peso = d.selectbox("Voto", ["uniform", "distance"], key="t110w", help="uniform: todos os vizinhos valem igual. distance: os mais próximos valem mais.")
        esticar = st.checkbox("Esticar a variável 2 por 30× (simula escalas diferentes)", key="t110e", help="Multiplica a coluna 2 por 30, como se ela estivesse em outra unidade.")
        padron = st.checkbox("Padronizar antes (StandardScaler)", value=False, key="t110s", help="Põe as duas colunas na mesma régua antes do KNN.")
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
        kmax = b.slider("k máximo", 15, 80, 40, 5, key="t110km", help="Até que k testar.")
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
    lab_objetivo='Três abas para brincar com o KNN. *Dados* é o formato dos pontos: *Luas* (duas meias-luas entrelaçadas), *Círculos* (uma classe dentro de um anel da outra), *Blocos* (dois montes), *Linear* (separáveis por uma reta) e *XOR* (as classes se alternam nos quatro cantos).\n\n- **Aba 1:** *k* é o número de vizinhos. *Distância* é como medir (*euclidean* = régua; *manhattan* = quarteirões; *chebyshev* = maior diferença). *Voto*: em *uniform* todos os vizinhos valem igual; em *distance* os mais próximos valem mais. As caixas simulam escalas diferentes e a padronização.\n- **Aba 2:** procura o melhor k.\n- **Aba 3:** compara três modelos nos mesmos dados.',
    lab_observe='- **Aba 1:** o mapa colorido mostra, para cada ponto do plano, a classe que o modelo diria. Com k = 1 há “ilhas” em volta de cada ponto (overfitting). Com k grande, o mapa fica suave. Ligue **Esticar** sem padronizar: uma coluna passa a dominar a distância e a acurácia cai. Padronize e ela se recupera.\n- **Aba 2:** o erro de treino é zero com k = 1, mas o erro na validação cruzada é alto. O melhor k fica no meio.\n- **Aba 3:** a logística só traça uma **reta**, então falha nos *Círculos* e no *XOR*. O Naive Bayes faz curvas, mas também falha no XOR. O KNN se adapta a todos.',
    quiz=[
        Q("Com k = 1, o erro de treino do KNN é…", ["Alto", "Zero (cada ponto é vizinho de si mesmo)", "Igual ao do teste", "Indefinido"], 1,
          "Cada ponto de treino tem a si próprio como vizinho mais próximo, por isso o k = 1 sempre acerta o treino."),
        Q("Um k muito grande tende a causar…", ["Overfitting", "Underfitting (fronteira suave demais)", "Escala errada", "Mais classes"], 1,
          "Com muitos vizinhos o voto fica genérico e perde os detalhes."),
        Q("Entre 3 vizinhos de uma fruta nova, 2 são maçãs e 1 é pera. O que o KNN (k = 3) responde?",
          ["Pera", "Maçã", "Não consegue decidir", "A média das duas"], 1, "A maioria dos vizinhos vota “maçã”."),
        Q("Por que padronizar antes do KNN?", ["Porque o sklearn exige", "Porque colunas com números grandes dominam a distância",
                                               "Para reduzir o k", "Para remover outliers"], 1, "A distância soma as contribuições das colunas, e escalas grandes dominam a soma."),
        Q("Por que o KNN é chamado de “preguiçoso” (lazy)?",
          ["Roda devagar sempre", "Não constrói um modelo no treino: guarda os dados e calcula na hora de prever", "Ignora colunas", "Usa poucos exemplos"], 1,
          "Todo o trabalho acontece na hora da previsão."),
    ],
    codigo='''
from sklearn.datasets import make_moons
from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Dados de exemplo: duas meias-luas com ruído
X, y = make_moons(400, noise=0.3, random_state=0)

# Pipeline: padroniza as colunas e depois aplica o KNN
pipe = make_pipeline(StandardScaler(), KNeighborsClassifier())

# Testa vários k (1, 3, 5, ...) e os dois tipos de voto, com validação cruzada
grade = {"kneighborsclassifier__n_neighbors": range(1, 40, 2),
         "kneighborsclassifier__weights": ["uniform", "distance"]}
busca = GridSearchCV(pipe, grade, cv=5).fit(X, y)
print("melhores parâmetros:", busca.best_params_)
print("acurácia (CV):", round(busca.best_score_, 3))
''',
)
