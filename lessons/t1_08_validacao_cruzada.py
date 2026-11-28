import numpy as np
import streamlit as st
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from core import ml
from core.lesson import Card, Lesson, Q

CARDS = [
    Card("O problema de uma única divisão",
         "Na parada 2 você viu que a nota no teste muda conforme **quais** exemplos caem nele. "
         "Se você usa uma única divisão treino/teste para comparar modelos ou escolher hiperparâmetros, "
         "pode estar escolhendo o modelo que teve sorte — ou “gastando” o teste ao decidir com ele."),
    Card("Treino, validação e teste",
         "A prática segura separa **três** conjuntos:\n\n"
         "- **Treino**: ajusta os parâmetros.\n- **Validação**: compara modelos e escolhe hiperparâmetros.\n"
         "- **Teste**: usado **uma vez**, no fim, para a nota final honesta.\n\n"
         "É a estratégia *holdout*. Boa, mas desperdiça dados e depende de uma única divisão."),
    Card("Validação cruzada k-fold",
         "Em vez de uma divisão, repita várias:\n\n"
         "1. Divida o treino em **k partes** (folds).\n2. Para cada parte: treine nas outras k−1 e valide nela.\n"
         "3. Tire a **média** (e o desvio) dos k resultados.\n\n"
         "Todo exemplo serve de validação exatamente uma vez. A estimativa é mais estável e aproveita melhor os dados. "
         "Valores usuais: k = 5 ou 10.", destaque="Custo: treinar k modelos em vez de um."),
    Card("O que observar nos resultados",
         "1. **Variabilidade entre folds**: desvio grande = desempenho instável (poucos dados, modelo sensível).\n"
         "2. **Viés × variância**: score de treino alto e de validação baixo = sobreajuste.\n"
         "3. **Comparação entre modelos**: compare **média ± desvio**; diferenças menores que o desvio não são confiáveis.",
         tipo="dica"),
    Card("Variantes importantes",
         "- **StratifiedKFold**: mantém a proporção das classes em cada fold (padrão para classificação).\n"
         "- **Leave-one-out**: k = n; preciso, mas caro.\n"
         "- **Séries temporais**: **não embaralhe** — valide sempre no futuro do que treinou (`TimeSeriesSplit`).\n"
         "- **Dados agrupados** (vários registros do mesmo paciente/cliente): use `GroupKFold`, senão há vazamento.", tipo="cuidado"),
    Card("Dentro de pipelines",
         "Para evitar vazamento, o pré-processamento (escala, imputação, seleção) tem que ser refeito **dentro de cada fold**. "
         "Passe um `Pipeline` para `cross_val_score` e isso acontece sozinho.", tipo="dica"),
]


@st.cache_data(show_spinner=False)
def _bc():
    d = load_breast_cancer()
    return d.data, d.target


def _mk(nome):
    if nome == "Regressão logística":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    if nome == "KNN (k=5)":
        return make_pipeline(StandardScaler(), KNeighborsClassifier(5))
    if nome == "Árvore (sem limite)":
        return DecisionTreeClassifier(random_state=0)
    return RandomForestClassifier(100, random_state=0, n_jobs=1)


def lab():
    X, y = _bc()
    a, b = st.columns(2)
    nome = a.selectbox("Modelo", ["Regressão logística", "KNN (k=5)", "Árvore (sem limite)", "Random Forest"], key="t108m")
    k = b.slider("Número de folds (k)", 2, 15, 5, key="t108k")
    modelo = _mk(nome)
    cv = StratifiedKFold(k, shuffle=True, random_state=0)
    sc = cross_val_score(modelo, X, y, cv=cv)

    f, (ax1, ax2) = ml.plt.subplots(1, 2, figsize=(10.8, 4))
    # painel 1: como os folds dividem os dados
    n = 60; idx = np.arange(n)
    for i, (_, te) in enumerate(StratifiedKFold(min(k, 8), shuffle=False).split(np.zeros(n), np.arange(n) % 2)):
        row = np.zeros(n); row[te] = 1
        ax1.imshow(row[None, :], extent=(0, n, i + .1, i + .9), cmap=ml.ListedColormap(["#cfe9e5", ml.AMBAR]) if hasattr(ml, "ListedColormap") else "BuGn",
                   aspect="auto", vmin=0, vmax=1)
    ax1.set_ylim(0, min(k, 8)); ax1.set_xlim(0, n); ax1.invert_yaxis(); ax1.set_yticks([i + .5 for i in range(min(k, 8))])
    ax1.set_yticklabels([f"rodada {i + 1}" for i in range(min(k, 8))]); ax1.set_xticks([]); ax1.grid(False)
    ax1.set_title("Laranja = validação; verde = treino")
    # painel 2: nota por fold
    ax2.bar(range(1, k + 1), sc, color=ml.VERDE, alpha=.9)
    ax2.axhline(sc.mean(), color=ml.AMBAR, lw=2.2, label=f"média {sc.mean():.3f}")
    ax2.set_ylim(max(.5, sc.min() - .05), 1.0); ax2.set_xlabel("fold"); ax2.set_ylabel("acurácia"); ax2.legend()
    ax2.set_title(f"Nota em cada fold (desvio {sc.std():.3f})")
    ml.mostrar(f)

    # comparação com holdout único
    outs = []
    for s in range(30):
        Xt, Xe, yt, ye = train_test_split(X, y, test_size=.2, random_state=s, stratify=y)
        outs.append(_mk(nome).fit(Xt, yt).score(Xe, ye))
    c1, c2, c3 = st.columns(3)
    c1.metric("Validação cruzada (média)", f"{sc.mean():.3f}", f"± {sc.std():.3f}", delta_color="off")
    c2.metric("Uma divisão única: pior–melhor", f"{min(outs):.2f} – {max(outs):.2f}")
    c3.metric("Custo (modelos treinados)", f"{k}×")
    st.caption("Com 30 divisões únicas diferentes, a nota varia (veja o intervalo pior–melhor); a média da validação cruzada resume isso em uma estimativa mais estável. "
               "Troque o modelo e compare a média **e** o desvio.")


LESSON = Lesson(
    id="validacao-cruzada", trilha="t1", num=8, parte="Parte 3 · Classificação e métricas",
    titulo="Validação cruzada",
    ideia="Uma nota só pode ser sorte. Várias notas, em várias divisões, contam a história inteira.",
    duracao="14 min", cards=CARDS, lab=lab, lab_titulo="Laboratório",
    quiz=[
        Q("Na validação cruzada com k = 5, quantas vezes cada exemplo é usado para validar?",
          ["Nenhuma", "Uma", "Cinco", "Quatro"], 1, "Cada exemplo cai em exatamente um fold de validação."),
        Q("Dois modelos têm média 0,91 ± 0,05 e 0,92 ± 0,05. O que dá para concluir?",
          ["O segundo é claramente melhor", "A diferença é menor que a variação: não é conclusiva",
           "O primeiro é melhor", "Os dois estão errados"], 1, "Diferenças menores que o desvio não são confiáveis."),
        Q("Para dados de série temporal, o correto é…",
          ["Embaralhar tudo e usar k-fold", "Validar sempre em períodos posteriores aos de treino", "Usar só o teste",
           "Ignorar a ordem"], 1, "Embaralhar vazaria futuro para o passado. Use TimeSeriesSplit."),
        Q("Por que passar um Pipeline para `cross_val_score`?",
          ["Fica mais bonito", "O pré-processamento é refeito só com o treino de cada fold, evitando vazamento",
           "Deixa o modelo mais preciso por si só", "É exigido pela documentação"], 1, "O `fit` do pré-processamento acontece dentro de cada rodada."),
    ],
    codigo='''
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = load_breast_cancer(return_X_y=True)
modelo = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
notas = cross_val_score(modelo, X, y, cv=cv, scoring="accuracy")
print(notas.round(3))
print(f"média {notas.mean():.3f}  ±  {notas.std():.3f}")
''',
)
