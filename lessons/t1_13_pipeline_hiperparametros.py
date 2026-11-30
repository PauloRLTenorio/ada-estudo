import numpy as np
import streamlit as st
from sklearn.model_selection import GridSearchCV, ParameterGrid, RandomizedSearchCV, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from core import ml
from core.lesson import Card, Lesson, Q

CARDS = [
    Card("Parâmetros × hiperparâmetros",
         "- **Parâmetros** são aprendidos pelo modelo, nos dados (os coeficientes de uma regressão, os valores de corte de uma árvore).\n"
         "- **Hiperparâmetros** são escolhas **suas**, feitas antes do treino (o k do KNN, a profundidade da árvore, o α da regularização).\n\n"
         "Hiperparâmetros bem escolhidos separam um modelo medíocre de um bom.",
         destaque="Parâmetro: o modelo aprende. Hiperparâmetro: você escolhe."),
    Card("Pipeline: a receita completa",
         "Um **Pipeline** encadeia as etapas de preparação e o modelo (por exemplo, `padronizar → modelo`) em **um único objeto** com `fit` e `predict`. Ganhos:\n\n"
         "- **Sem vazamento:** cada etapa só aprende com o treino de cada rodada de validação (parada 2).\n"
         "- **Reprodutível:** o mesmo objeto vai para a produção.\n"
         "- **Pesquisável:** dá para buscar hiperparâmetros de **todas** as etapas juntas, usando o nome `etapa__parametro` (por exemplo `knn__n_neighbors`).", tipo="dica"),
    Card("Grid Search: testar tudo",
         "Você define uma **grade** de valores para cada hiperparâmetro, e o **Grid Search** testa **todas as combinações**, cada uma com validação cruzada.\n\n"
         "Exemplo: 5 valores de `max_depth` × 4 de `min_samples_leaf` × 5 folds = **100 treinos**. "
         "É completo e fácil de entender, mas o custo **explode** conforme você acrescenta hiperparâmetros.",
         destaque="Custo do grid = (tamanho de cada lista, multiplicados) × folds."),
    Card("Random Search: sortear",
         "Em vez de testar tudo, o **Random Search** **sorteia** um número fixo de combinações (por exemplo, 30). "
         "Funciona surpreendentemente bem: nem todos os hiperparâmetros importam igualmente, e sortear testa **mais valores diferentes** dos que importam do que um grid com o mesmo número de treinos. "
         "Você controla o custo com `n_iter`.",
         tipo="ideia"),
    Card("Buscas mais inteligentes",
         "Existem buscas que usam os resultados anteriores para decidir o que testar a seguir (otimização bayesiana, Optuna, Hyperband). "
         "Valem a pena quando cada treino é caro. O princípio é o mesmo: **explorar combinações medindo com validação cruzada**."),
    Card("Cuidados",
         "- Faça a busca **só no treino** (com validação cruzada). O **teste** fica trancado até o fim: olhar nele para escolher hiperparâmetros é vazamento.\n"
         "- Para hiperparâmetros como α e C, teste valores em **escala de potências de 10** (0,001; 0,01; 0,1; 1; 10…).\n"
         "- A melhor nota da busca é otimista. Confirme no teste, uma única vez.\n"
         "- Se o melhor valor estiver na **borda** da grade, amplie a grade: o melhor pode estar além.", tipo="cuidado"),
]

ESPACOS = {
    "KNN": {"modelo": lambda: Pipeline([("esc", StandardScaler()), ("m", KNeighborsClassifier())]),
            "x": ("m__n_neighbors", list(range(1, 32, 2))), "y": ("m__weights", ["uniform", "distance"])},
    "Árvore": {"modelo": lambda: Pipeline([("m", DecisionTreeClassifier(random_state=0))]),
               "x": ("m__max_depth", list(range(1, 13))), "y": ("m__min_samples_leaf", [1, 2, 5, 10, 20])},
}


@st.cache_data(show_spinner=False)
def _busca(qual, metodo, n_iter, seed):
    X, y = ml.dados2d("Luas", 500, .45)
    Xt, Xe, yt, ye = train_test_split(X, y, test_size=.3, stratify=y, random_state=0)
    e = ESPACOS[qual]
    grade = {e["x"][0]: e["x"][1], e["y"][0]: e["y"][1]}
    if metodo == "Grid Search":
        b = GridSearchCV(e["modelo"](), grade, cv=5).fit(Xt, yt)
    else:
        b = RandomizedSearchCV(e["modelo"](), grade, n_iter=n_iter, cv=5, random_state=seed).fit(Xt, yt)
    res = b.cv_results_
    pts = [(p[e["x"][0]], p[e["y"][0]], s) for p, s in zip(res["params"], res["mean_test_score"])]
    return pts, b.best_params_, b.best_score_, b.score(Xe, ye), len(res["params"])


def lab():
    a, b, c, d = st.columns(4)
    qual = a.selectbox("Modelo", list(ESPACOS), key="t113q", help="KNN: busca k e o tipo de voto. Árvore: busca profundidade e mínimo por folha.")
    metodo = b.selectbox("Busca", ["Grid Search", "Random Search"], key="t113m", help="Grid: todas as combinações. Random: algumas, sorteadas.")
    n_iter = c.slider("n_iter (Random)", 3, 40, 12, key="t113i", disabled=metodo == "Grid Search", help="Quantas combinações o Random Search sorteia.")
    seed = d.number_input("Semente", 0, 99, 0, key="t113s", disabled=metodo == "Grid Search", help="Muda o sorteio do Random Search.")
    pts, best, best_s, teste, n = _busca(qual, metodo, n_iter, int(seed))
    e = ESPACOS[qual]
    ys = list(e["y"][1])
    f, ax = ml.fig(7.2, 4)
    xv = np.array([p[0] for p in pts], float); yv = np.array([ys.index(p[1]) for p in pts]); sv = np.array([p[2] for p in pts])
    sc = ax.scatter(xv, yv, c=sv, cmap="YlGn", s=260 if metodo == "Grid Search" else 190, edgecolor="#1d2b2a", linewidth=.6, vmin=max(sv.min() - .01, .5))
    bi = int(np.argmax(sv)); ax.scatter([xv[bi]], [yv[bi]], s=520, facecolors="none", edgecolors=ml.ROSA, linewidths=2.6)
    ax.set_yticks(range(len(ys))); ax.set_yticklabels([str(v) for v in ys]); ax.set_xlabel(e["x"][0].split("__")[1]); ax.set_ylabel(e["y"][0].split("__")[1])
    f.colorbar(sc, ax=ax, label="acurácia média (CV)"); ax.grid(alpha=.3)
    ml.mostrar(f)
    k1, k2, k3 = st.columns(3)
    k1.metric("Combinações testadas", n); k2.metric("Treinos (× 5 folds)", n * 5); k3.metric("Melhor nota (CV)", f"{best_s:.3f}")
    st.success(f"Melhor combinação: **{best}** · nota no teste (uma única vez): **{teste:.3f}**")
    st.caption("Cada ponto é uma combinação testada; a cor é a nota por validação cruzada e o círculo rosa marca a melhor. "
               "Compare o Grid (cobre tudo) com o Random (poucos pontos, muitas vezes quase tão bom). Troque a semente e veja o Random mudar.")


LESSON = Lesson(
    id="pipeline-hiperparametros", trilha="t1", num=13, parte="Parte 5 · Melhorando e juntando tudo",
    titulo="Pipeline e otimização de hiperparâmetros",
    ideia="Encadear as etapas sem vazamento e deixar a validação cruzada escolher os ajustes do modelo.",
    duracao="16 min", cards=CARDS, lab=lab, lab_titulo="Laboratório",
    lab_objetivo='Os dados são **simulados** (duas meias-luas). Você escolhe um modelo e um jeito de buscar o melhor ajuste.\n\n- **Modelo:** *KNN* (busca k e o tipo de voto) ou *Árvore* (busca a profundidade e o mínimo de exemplos por folha).\n- **Busca:** *Grid Search* testa todas as combinações. *Random Search* sorteia algumas.\n- **n_iter:** quantas combinações o Random sorteia. **Semente:** muda o sorteio.',
    lab_observe='- Cada **ponto** do gráfico é uma combinação testada. A **cor** é a nota na validação cruzada (mais escuro = melhor), e o **círculo rosa** marca a melhor.\n- O Grid cobre tudo, mas custa mais treinos. O Random testa poucos pontos, e a melhor nota costuma ser quase igual. Troque a **semente** e veja o Random mudar.\n- O teste só aparece no fim, **uma vez**, depois de escolher a melhor combinação.',
    quiz=[
        Q("Qual é um hiperparâmetro?", ["O coeficiente da regressão", "O k do KNN", "O valor de corte aprendido por uma árvore", "A média do padronizador"], 1,
          "O k é definido por você antes do treino. Os outros são aprendidos nos dados."),
        Q("Com 5 valores de A, 4 de B e validação cruzada de 5 folds, quantos treinos faz um Grid Search?", ["9", "20", "100", "25"], 2, "5 × 4 combinações × 5 folds = 100."),
        Q("Uma vantagem do Random Search sobre o Grid Search é…",
          ["Testar mais combinações", "Custo controlável (n_iter), explorando mais valores de cada parâmetro", "Dispensar a validação cruzada", "Garantir o ótimo"], 1,
          "Você escolhe o orçamento e ainda cobre bem o espaço."),
        Q("Onde fica o conjunto de teste durante a busca de hiperparâmetros?",
          ["Usado em cada rodada", "Intocado até o final", "Misturado ao treino", "Descartado"], 1, "Usá-lo para decidir é vazamento: a nota final deixaria de ser honesta."),
        Q("Por que usar um Pipeline junto com a busca?",
          ["Para o código ficar curto", "Para que o padronizador e o modelo sejam ajustados juntos, só com o treino de cada rodada", "Para treinar mais rápido", "Para testar mais combinações"], 1,
          "O pipeline refaz o pré-processamento em cada rodada, sem vazamento, e permite buscar o hiperparâmetro de qualquer etapa."),
    ],
    codigo='''
from sklearn.datasets import make_moons
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from scipy.stats import randint

# Dados de exemplo e separação em treino e teste (o teste fica trancado)
X, y = make_moons(500, noise=0.45, random_state=0)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, stratify=y, random_state=0)

# Pipeline com nomes nas etapas: "esc" (padronizar) e "knn" (modelo)
pipe = Pipeline([("esc", StandardScaler()), ("knn", KNeighborsClassifier())])

# Grid Search: testa todas as combinações (16 valores de k x 2 tipos de voto)
grid = GridSearchCV(pipe, {"knn__n_neighbors": range(1, 32, 2), "knn__weights": ["uniform", "distance"]}, cv=5).fit(X_tr, y_tr)
# Random Search: sorteia só 12 combinações
rand = RandomizedSearchCV(pipe, {"knn__n_neighbors": randint(1, 40), "knn__weights": ["uniform", "distance"]},
                          n_iter=12, cv=5, random_state=0).fit(X_tr, y_tr)

# Mostra o melhor de cada um e a nota no teste (usado uma única vez)
for nome, b in [("grid", grid), ("random", rand)]:
    print(nome, b.best_params_, round(b.best_score_, 3), "teste:", round(b.score(X_te, y_te), 3))
''',
)
