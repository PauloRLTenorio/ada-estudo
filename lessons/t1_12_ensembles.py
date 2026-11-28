import numpy as np
import streamlit as st
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import (AdaBoostClassifier, BaggingClassifier, GradientBoostingClassifier,
                              RandomForestClassifier)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.tree import DecisionTreeClassifier

from core import ml
from core.lesson import Card, Lesson, Q

CARDS = [
    Card("A sabedoria da multidão",
         "Um único modelo erra de um jeito; vários modelos **diferentes** erram de jeitos diferentes — e combinar suas respostas costuma errar menos. "
         "Isso é um **ensemble** (método de conjunto). Os três grandes sabores são **bagging**, **boosting** e **stacking**."),
    Card("Bagging",
         "*Bootstrap AGGregatING*: \n\n1. Sorteie várias amostras **com reposição** do treino (cada uma é um *bootstrap*).\n"
         "2. Treine um modelo (geralmente uma árvore) em cada amostra, **em paralelo**.\n3. Combine: **voto** (classificação) ou **média** (regressão).\n\n"
         "Como cada modelo vê dados ligeiramente diferentes, os erros aleatórios se cancelam: o bagging **reduz a variância**.",
         destaque="Bagging estabiliza modelos instáveis, como árvores profundas."),
    Card("Random Forest",
         "É o bagging de árvores com um truque a mais: em cada divisão, a árvore só considera um **subconjunto aleatório de variáveis**. "
         "Isso **descorrelaciona** as árvores — e árvores menos parecidas formam um comitê melhor.\n\n"
         "Bônus: os exemplos que ficam de fora de cada bootstrap (**OOB**) servem de validação gratuita, e a floresta dá a **importância das variáveis**.",
         tipo="ideia"),
    Card("Boosting",
         "Em vez de modelos independentes, treina-os **em sequência**: cada novo modelo foca nos **erros dos anteriores**.\n\n"
         "- **AdaBoost**: aumenta o peso dos exemplos que o modelo anterior errou.\n"
         "- **Gradient Boosting / XGBoost / LightGBM**: cada árvore nova ajusta o **resíduo** (gradiente do erro) do conjunto até ali.\n\n"
         "O boosting **reduz o viés** (e cuidado com a variância). Costuma dar as melhores notas em dados tabulares — com atenção ao overfitting.",
         tipo="ideia"),
    Card("Stacking",
         "Treina modelos de **tipos diferentes** (por exemplo, logística, KNN e floresta) e usa um **modelo final** para aprender a combinar as previsões deles. "
         "Mais complexo e custoso; compensa quando os modelos-base erram em lugares distintos.", tipo="dica"),
    Card("Quando usar cada um",
         "- Modelo instável (árvore profunda), quer **estabilidade** → bagging / Random Forest.\n"
         "- Modelo simples demais, quer **mais precisão** → boosting.\n"
         "- Quer o máximo e tem tempo/dados → stacking, com validação cuidadosa.\n\n"
         "Atenção: ensembles perdem a interpretabilidade de uma árvore só. Use **importância de variáveis** e outras ferramentas de explicação.",
         tipo="cuidado"),
]


@st.cache_data(show_spinner=False)
def _bc():
    d = load_breast_cancer()
    return d.data, d.target, list(d.feature_names)


def _mk(nome, n, prof):
    if nome == "Árvore única":
        return DecisionTreeClassifier(max_depth=prof, random_state=0)
    if nome == "Bagging de árvores":
        return BaggingClassifier(DecisionTreeClassifier(max_depth=prof), n_estimators=n, random_state=0)
    if nome == "Random Forest":
        return RandomForestClassifier(n_estimators=n, max_depth=prof, random_state=0)
    if nome == "AdaBoost":
        return AdaBoostClassifier(DecisionTreeClassifier(max_depth=max(prof, 1)), n_estimators=n, random_state=0)
    return GradientBoostingClassifier(n_estimators=n, max_depth=max(1, min(prof, 4)), random_state=0)


def lab():
    t1, t2, t3 = st.tabs(["🌲 Comparar na fronteira", "📊 Mais árvores, melhor?", "🔑 Importância das variáveis"])
    with t1:
        a, b, c, d = st.columns(4)
        ds = a.selectbox("Dados", ml.DATASETS_2D, index=0, key="t112ds")
        nome = b.selectbox("Modelo", ["Árvore única", "Bagging de árvores", "Random Forest", "AdaBoost", "Gradient Boosting"], index=2, key="t112m")
        n = c.slider("Nº de árvores", 1, 300, 100, key="t112n")
        prof = d.slider("Profundidade máx.", 1, 12, 5, key="t112p")
        X, y = ml.dados2d(ds, 350, .45)
        Xt, Xe, yt, ye = train_test_split(X, y, test_size=.3, stratify=y, random_state=2)
        m = _mk(nome, n, prof).fit(Xt, yt)
        f, ax = ml.fig(6.6, 4.4)
        ml.fronteira(ax, m, X, y, titulo=f"{nome} — treino {m.score(Xt, yt):.0%} · teste {m.score(Xe, ye):.0%}")
        ml.mostrar(f)
        st.caption("Compare a **Árvore única** (fronteira recortada, instável) com a **Random Forest** (suavizada pelo voto de muitas árvores).")
    with t2:
        a, b = st.columns(2)
        quem = a.selectbox("Modelo", ["Random Forest", "AdaBoost", "Gradient Boosting"], key="t112q")
        prof = b.slider("Profundidade máx.", 1, 8, 3, key="t112qp")
        X, y, _ = _bc()
        Xt, Xe, yt, ye = train_test_split(X, y, test_size=.3, stratify=y, random_state=0)
        ns = [1, 2, 5, 10, 20, 40, 80, 150, 250]
        tr, te = [], []
        for n in ns:
            mm = _mk(quem, n, prof).fit(Xt, yt)
            tr.append(mm.score(Xt, yt)); te.append(mm.score(Xe, ye))
        f, ax = ml.fig(7, 3.8)
        ax.plot(ns, tr, color=ml.VERDE, lw=2, marker="o", label="treino"); ax.plot(ns, te, color=ml.ROSA, lw=2, marker="o", label="teste")
        ax.set_xscale("log"); ax.set_xlabel("número de árvores (escala log)"); ax.set_ylabel("acurácia"); ax.legend(); ax.set_ylim(.85, 1.01)
        ml.mostrar(f)
        st.caption("Na floresta, mais árvores quase nunca pioram (a nota estabiliza). No boosting, árvores demais podem começar a decorar o treino.")
    with t3:
        X, y, nomes = _bc()
        n = st.slider("Árvores da floresta", 20, 300, 150, 10, key="t112i")
        m = RandomForestClassifier(n_estimators=n, random_state=0, oob_score=True, n_jobs=1).fit(X, y)
        imp = m.feature_importances_; ordem = np.argsort(imp)[::-1][:12]
        f, ax = ml.fig(7, 4.2)
        ax.barh([nomes[i] for i in ordem][::-1], imp[ordem][::-1], color=ml.VERDE)
        ax.set_xlabel("importância (redução média de impureza)")
        ml.mostrar(f)
        st.metric("Acurácia OOB (validação “de graça”)", f"{m.oob_score_:.3f}")
        st.caption("Base pública de câncer de mama (scikit-learn). A importância mostra quais medidas a floresta mais usou — útil, mas não é causalidade.")


LESSON = Lesson(
    id="ensembles", trilha="t1", num=12, parte="Parte 4 · Modelos clássicos",
    titulo="Ensembles: Bagging, Random Forest e Boosting",
    ideia="Combinar muitos modelos fracos em um modelo forte — de duas maneiras muito diferentes.",
    duracao="18 min", cards=CARDS, lab=lab, lab_titulo="Laboratório",
    quiz=[
        Q("O bagging reduz principalmente…", ["O viés", "A variância", "O número de variáveis", "O tempo de treino"], 1,
          "Médias/votos de modelos treinados em amostras diferentes estabilizam as previsões."),
        Q("O que a Random Forest acrescenta ao bagging de árvores?",
          ["Pesos para os erros", "Sorteio de um subconjunto de variáveis em cada divisão", "Menos dados", "Uma rede neural"], 1,
          "Isso descorrelaciona as árvores e melhora o comitê."),
        Q("No boosting, cada novo modelo…", ["É treinado independentemente", "Foca nos erros dos modelos anteriores", "Usa só a classe minoritária", "Substitui o anterior"], 1,
          "O treino é sequencial e corrige o que ficou mal."),
        Q("As amostras que ficam de fora de cada bootstrap (OOB) servem para…",
          ["Aumentar o treino", "Estimar o desempenho sem precisar separar um teste", "Escolher o limiar", "Reduzir variáveis"], 1,
          "Cada árvore é avaliada nos exemplos que ela não viu."),
    ],
    codigo='''
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier
from sklearn.model_selection import cross_val_score
from sklearn.tree import DecisionTreeClassifier

X, y = load_breast_cancer(return_X_y=True)
modelos = {
    "árvore": DecisionTreeClassifier(random_state=0),
    "random forest": RandomForestClassifier(300, random_state=0),
    "adaboost": AdaBoostClassifier(n_estimators=200, random_state=0),
    "gradient boosting": GradientBoostingClassifier(random_state=0),
}
for nome, m in modelos.items():
    s = cross_val_score(m, X, y, cv=5)
    print(f"{nome:18s} {s.mean():.3f} ± {s.std():.3f}")

rf = RandomForestClassifier(300, oob_score=True, random_state=0).fit(X, y)
print("OOB:", rf.oob_score_, "| maior importância:", rf.feature_importances_.argmax())
''',
)
