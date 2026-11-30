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
    Card("Uma nota só pode ser sorte",
         "Na parada 2 você viu que a nota no teste muda conforme **quais** exemplos caem nele. "
         "Se você usa **uma única divisão** treino/teste para comparar modelos ou escolher hiperparâmetros (como o α e o C), "
         "pode acabar escolhendo o modelo que teve sorte, ou “gastando” o teste ao decidir com ele.",
         destaque="Uma nota é uma foto. Várias notas contam a história."),
    Card("Treino, validação e teste",
         "A prática segura separa **três** conjuntos:\n\n"
         "- **Treino:** o modelo aprende com ele.\n"
         "- **Validação:** você compara modelos e escolhe hiperparâmetros com ele.\n"
         "- **Teste:** usado **uma vez**, no fim, para a nota final honesta.\n\n"
         "Essa estratégia se chama *holdout*. É boa, mas desperdiça dados e depende de uma única divisão."),
    Card("Validação cruzada k-fold",
         "Em vez de uma divisão, repetimos várias. É a **validação cruzada**:\n\n"
         "1. Divida os dados em **k partes** iguais (chamadas *folds*; por exemplo, k = 5).\n"
         "2. Rode k rodadas. Em cada uma, **uma parte vira a validação** e as outras k−1 viram o treino.\n"
         "3. Tire a **média** (e o desvio) das k notas.\n\n"
         "Todo exemplo serve de validação **exatamente uma vez**. A estimativa fica mais estável e aproveita melhor os dados. "
         "Valores usuais: k = 5 ou 10.", destaque="Custo: treinar k modelos em vez de um."),
    Card("Média e desvio: como ler os resultados",
         "Você terá k notas. Observe:\n\n"
         "1. **A média:** a estimativa do desempenho.\n"
         "2. **O desvio** (o quanto as notas variam de um fold para outro): desvio grande significa desempenho instável.\n"
         "3. **A comparação entre modelos:** compare **média ± desvio**. Se a diferença entre dois modelos é menor que o desvio, ela **não é confiável**.\n\n"
         "Exemplo: 0,91 ± 0,05 contra 0,92 ± 0,05 é praticamente um empate.",
         tipo="dica"),
    Card("Candidatos no laboratório",
         "No laboratório você compara quatro modelos pelo método da validação cruzada: a **regressão logística** (que você já conhece) e três que "
         "ainda vão aparecer: **KNN** (parada 10), **árvore de decisão** (parada 11) e **Random Forest** (parada 12). "
         "Por enquanto, trate-os como “candidatos”: o foco aqui é o **método de comparar**, não o modelo.\n\n"
         "Os dados são uma base pública de exames de câncer de mama (569 pacientes, 30 medidas por paciente) e a resposta é se o tumor é benigno ou maligno.",
         tipo="dica"),
    Card("Variantes importantes",
         "- **StratifiedKFold:** mantém a proporção das categorias em cada fold. É o padrão para classificação.\n"
         "- **Leave-one-out:** k = n (cada exemplo é um fold). Preciso, mas caro.\n"
         "- **Séries temporais** (dados ao longo do tempo): **não embaralhe**. Valide sempre no futuro do que foi treinado (`TimeSeriesSplit`).\n"
         "- **Dados agrupados** (vários registros do mesmo paciente ou cliente): use `GroupKFold`, senão há vazamento.", tipo="cuidado"),
    Card("Dentro de pipelines",
         "Para evitar vazamento (parada 2), o pré-processamento (padronização, escolha de colunas…) tem que ser refeito **dentro de cada fold**. "
         "Passe um `Pipeline` para o `cross_val_score` e isso acontece sozinho.", tipo="dica"),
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
    nome = a.selectbox("Modelo", ["Regressão logística", "KNN (k=5)", "Árvore (sem limite)", "Random Forest"], key="t108m", help="A regressão logística já foi vista. Os outros três aparecem nas paradas 10, 11 e 12; aqui servem só como candidatos para comparar.")
    k = b.slider("Número de folds (k)", 2, 15, 5, key="t108k", help="Em quantas partes os dados são divididos (e quantas rodadas são feitas).")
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
    lab_objetivo='Você vai comparar dois jeitos de medir um modelo: a **validação cruzada** e uma **única divisão** treino/teste.\n\n- **Modelo:** o candidato a ser avaliado (a regressão logística você já conhece; os outros três virão nas próximas paradas).\n- **Número de folds (k):** em quantas partes os dados são divididos. Mais folds significa mais rodadas.\n\nOs dados são exames de câncer de mama (tumor benigno ou maligno).',
    lab_observe='- **Gráfico da esquerda:** cada linha é uma rodada. A faixa laranja é a parte usada para validar naquela rodada, e o verde é o treino. A laranja anda de rodada em rodada.\n- **Gráfico da direita:** a nota de cada fold. A linha laranja é a média. Se as barras variam muito, o desempenho é instável.\n- **Os números embaixo:** repetindo a divisão única 30 vezes, a nota oscila (intervalo pior–melhor). A média da validação cruzada resume isso numa estimativa só. Troque o modelo e compare a **média e o desvio**.',
    quiz=[
        Q("Na validação cruzada com k = 5, quantas vezes cada exemplo é usado para validar?",
          ["Nenhuma", "Uma", "Cinco", "Quatro"], 1, "Cada exemplo cai em exatamente um fold de validação."),
        Q("Qual a vantagem da validação cruzada sobre uma única divisão treino/teste?",
          ["É mais rápida", "A estimativa é mais estável, pois usa várias divisões", "Dispensa o conjunto de teste final", "Aumenta o número de colunas"], 1,
          "Uma média de várias notas é menos sujeita à sorte de uma divisão só. O custo é treinar k modelos."),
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

# Dados reais: exames de câncer de mama (X) e se o tumor é benigno ou maligno (y)
X, y = load_breast_cancer(return_X_y=True)

# Pipeline: padroniza e depois treina. Dentro da validação cruzada, a padronização é refeita em cada rodada
modelo = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))

# 5 folds, mantendo a proporção das categorias (Stratified) e embaralhando antes
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
notas = cross_val_score(modelo, X, y, cv=cv, scoring="accuracy")   # uma nota por rodada
print(notas.round(3))
print(f"média {notas.mean():.3f}  ±  {notas.std():.3f}")
''',
)
