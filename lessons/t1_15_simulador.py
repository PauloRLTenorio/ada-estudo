import numpy as np
import pandas as pd
import streamlit as st
from sklearn.datasets import load_breast_cancer, load_digits, load_iris, load_wine
from sklearn.decomposition import PCA
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from core import ml
from core.lesson import Card, Lesson, Q

CARDS = [
    Card("Seu laboratório livre",
         "Aqui não há roteiro. **Escolha os dados, escolha o modelo, mexa nos hiperparâmetros** e veja o resultado. "
         "É o lugar para testar ideias: “e se eu aumentar o k?”, “e se eu não padronizar?”, sem escrever uma linha de código.",
         destaque="No fim, o simulador escreve o código equivalente do que você montou."),
    Card("Os dados disponíveis",
         "Há dois grupos de dados:\n\n"
         "- **Dados 2D simulados** (Luas, Círculos, Blocos, Linear, XOR): só duas colunas, então você consegue **ver** a fronteira de decisão.\n"
         "- **Dados reais**: *câncer de mama* (2 classes), *vinhos* (3 tipos de vinho, segundo medidas químicas), *íris* (3 espécies de flor, segundo medidas das pétalas) "
         "e *dígitos* (imagens 8×8 de números escritos à mão, 10 classes).\n\n"
         "Nos dados reais há muitas colunas, então o gráfico mostra uma **“sombra” em 2D** feita pelo PCA, uma técnica de resumir colunas que você verá na Trilha 2.",
         tipo="dica"),
    Card("Como usar bem",
         "1. Comece pelos dados 2D (Luas, Círculos…), em que dá para **ver** a fronteira.\n"
         "2. Troque de modelo mantendo os dados e compare as formas e as notas.\n"
         "3. Passe para os dados reais e olhe a validação cruzada, não só o teste.\n"
         "4. Desligue a padronização e veja quem sofre (KNN, SVM, redes) e quem não liga (árvores, florestas).",
         tipo="dica"),
    Card("O que observar",
         "- **Treino bem acima do teste:** sobreajuste. Simplifique ou regularize.\n"
         "- **Os dois baixos:** subajuste. Aumente a complexidade ou use colunas melhores.\n"
         "- **Teste que muda muito** de uma divisão para outra: olhe a validação cruzada e o seu desvio.\n"
         "- Com **várias classes**, a **matriz de confusão** mostra quais classes são confundidas entre si. O **F1 macro** é o F1 (parada 7) calculado para cada classe e depois tirada a média.",
         tipo="ideia"),
    Card("Modelos que ainda vão aparecer",
         "O simulador também tem a **SVM** e a **rede neural (MLP)**. Vamos estudá-las a fundo na **Trilha 2**. "
         "Aproveite para dar uma espiada nelas agora e voltar aqui depois para comparar.", tipo="dica"),
]

DADOS_REAIS = {"Câncer de mama (2 classes, 30 var.)": load_breast_cancer, "Vinhos (3 classes, 13 var.)": load_wine,
               "Íris (3 classes, 4 var.)": load_iris, "Dígitos 8×8 (10 classes, 64 var.)": load_digits}
MODELOS = ["Regressão logística", "KNN", "Árvore de decisão", "Random Forest", "Gradient Boosting", "Naive Bayes", "SVM", "Rede neural (MLP)"]
PRECISA_ESCALA = {"Regressão logística", "KNN", "SVM", "Rede neural (MLP)"}


@st.cache_data(show_spinner=False)
def _carregar(nome, n, ruido):
    if nome in ml.DATASETS_2D:
        X, y = ml.dados2d(nome, n, ruido)
        return X, y, ["x1", "x2"], True
    d = DADOS_REAIS[nome]()
    return d.data, d.target, list(getattr(d, "feature_names", [f"v{i}" for i in range(d.data.shape[1])])), False


def _montar(nome, P):
    if nome == "Regressão logística":
        return LogisticRegression(C=P["C"], max_iter=3000), f'LogisticRegression(C={P["C"]}, max_iter=3000)'
    if nome == "KNN":
        return (KNeighborsClassifier(P["k"], weights=P["peso"]), f'KNeighborsClassifier(n_neighbors={P["k"]}, weights="{P["peso"]}")')
    if nome == "Árvore de decisão":
        return (DecisionTreeClassifier(max_depth=P["prof"], min_samples_leaf=P["folha"], random_state=0),
                f'DecisionTreeClassifier(max_depth={P["prof"]}, min_samples_leaf={P["folha"]}, random_state=0)')
    if nome == "Random Forest":
        return (RandomForestClassifier(P["n"], max_depth=P["prof"], random_state=0),
                f'RandomForestClassifier(n_estimators={P["n"]}, max_depth={P["prof"]}, random_state=0)')
    if nome == "Gradient Boosting":
        return (GradientBoostingClassifier(n_estimators=P["n"], learning_rate=P["lr"], max_depth=P["prof"], random_state=0),
                f'GradientBoostingClassifier(n_estimators={P["n"]}, learning_rate={P["lr"]}, max_depth={P["prof"]}, random_state=0)')
    if nome == "Naive Bayes":
        return GaussianNB(), "GaussianNB()"
    if nome == "SVM":
        return (SVC(C=P["C"], gamma=P["gamma"], kernel=P["kernel"]), f'SVC(C={P["C"]}, gamma="{P["gamma"]}", kernel="{P["kernel"]}")')
    return (MLPClassifier(hidden_layer_sizes=P["camadas"], alpha=P["alpha"], max_iter=800, random_state=0),
            f'MLPClassifier(hidden_layer_sizes={P["camadas"]}, alpha={P["alpha"]}, max_iter=800, random_state=0)')


def _params(nome):
    P = {}
    if nome in ("Regressão logística", "SVM"):
        P["C"] = st.select_slider("C", [0.001, 0.01, 0.1, 1, 10, 100, 1000], value=1, key="t115C")
    if nome == "SVM":
        P["gamma"] = st.selectbox("gamma", ["scale", "auto"], key="t115g"); P["kernel"] = st.selectbox("kernel", ["rbf", "linear", "poly"], key="t115ker")
    if nome == "KNN":
        P["k"] = st.slider("n_neighbors", 1, 51, 5, 2, key="t115k"); P["peso"] = st.selectbox("weights", ["uniform", "distance"], key="t115w")
    if nome in ("Árvore de decisão", "Random Forest", "Gradient Boosting"):
        P["prof"] = st.slider("max_depth", 1, 15, 4 if nome != "Random Forest" else 6, key="t115pf")
    if nome == "Árvore de decisão":
        P["folha"] = st.slider("min_samples_leaf", 1, 30, 1, key="t115lf")
    if nome in ("Random Forest", "Gradient Boosting"):
        P["n"] = st.slider("n_estimators", 10, 300, 100, 10, key="t115n")
    if nome == "Gradient Boosting":
        P["lr"] = st.select_slider("learning_rate", [0.01, 0.03, 0.1, 0.3, 1.0], value=0.1, key="t115lr")
    if nome == "Rede neural (MLP)":
        opcoes = {"(8,)": (8,), "(16,)": (16,), "(32, 16)": (32, 16), "(64, 32)": (64, 32)}
        c = st.selectbox("camadas ocultas", list(opcoes), index=1, key="t115c")
        P["camadas"] = opcoes[c]
        P["alpha"] = st.select_slider("alpha (L2)", [0.0001, 0.001, 0.01, 0.1, 1.0], value=0.001, key="t115al")
    return P


def lab():
    esq, dir_ = st.columns([1, 2.4])
    with esq:
        st.markdown("**1 · Dados**")
        nome_d = st.selectbox("Conjunto", ml.DATASETS_2D + list(DADOS_REAIS), key="t115dados", label_visibility="collapsed")
        n, ruido = 320, 0.35
        if nome_d in ml.DATASETS_2D:
            n = st.slider("Pontos", 100, 800, 320, 20, key="t115n2d", help="Quantos pontos existem."); ruido = st.slider("Ruído", 0.05, 0.8, 0.35, 0.05, key="t115r2d", help="O quanto os pontos se misturam.")
        teste = st.slider("Fração de teste", 0.1, 0.5, 0.3, 0.05, key="t115te", help="Quanto dos dados fica guardado para o teste.")
        st.markdown("**2 · Modelo**")
        nome_m = st.selectbox("Algoritmo", MODELOS, key="t115m", label_visibility="collapsed")
        escala = st.checkbox("Padronizar variáveis (StandardScaler)", value=nome_m in PRECISA_ESCALA, key=f"t115esc{nome_m}", help="Põe as colunas na mesma régua antes do modelo.")
        P = _params(nome_m)
    X, y, nomes, eh2d = _carregar(nome_d, n, ruido)
    Xt, Xe, yt, ye = train_test_split(X, y, test_size=teste, stratify=y, random_state=0)
    base, cod = _montar(nome_m, P)
    modelo = make_pipeline(StandardScaler(), base) if escala else base
    try:
        modelo.fit(Xt, yt)
    except Exception as e:  # noqa: BLE001
        dir_.error(f"Não foi possível treinar com esses ajustes: {e}")
        return
    acc_tr, acc_te = modelo.score(Xt, yt), modelo.score(Xe, ye)
    cv = cross_val_score(modelo, Xt, yt, cv=StratifiedKFold(5, shuffle=True, random_state=0))
    pred = modelo.predict(Xe)
    with dir_:
        if eh2d:
            f, ax = ml.fig(6.6, 4.4)
            ml.fronteira(ax, modelo, X, y, titulo=f"{nome_m}")
            ml.mostrar(f)
        else:
            Z = PCA(2).fit_transform(StandardScaler().fit_transform(X))
            f, (ax1, ax2) = ml.plt.subplots(1, 2, figsize=(10.5, 4))
            classes = sorted(set(y))
            for c in classes:
                ax1.scatter(*Z[y == c].T, s=14, color=ml.CLASSES[c % 4] if len(classes) <= 4 else None, alpha=.7, label=str(c))
            ax1.set_title("Dados projetados (PCA 2D)"); ax1.set_xlabel("PC1"); ax1.set_ylabel("PC2"); ax1.grid(False)
            if len(classes) <= 10:
                ax1.legend(fontsize=7, ncol=2)
            cm = confusion_matrix(ye, pred)
            ax2.imshow(cm, cmap="BuGn"); ax2.set_title("Matriz de confusão (teste)"); ax2.set_xlabel("previsto"); ax2.set_ylabel("real"); ax2.grid(False)
            if cm.shape[0] <= 4:
                for (i, j), v in np.ndenumerate(cm):
                    ax2.text(j, i, int(v), ha="center", va="center", color="#1d2b2a")
            ml.mostrar(f)
    k = st.columns(4)
    k[0].metric("Acurácia no treino", f"{acc_tr:.1%}"); k[1].metric("Acurácia no teste", f"{acc_te:.1%}")
    k[2].metric("Validação cruzada (5)", f"{cv.mean():.1%}", f"± {cv.std():.1%}", delta_color="off")
    k[3].metric("F1 (macro)", f"{f1_score(ye, pred, average='macro'):.2f}")
    gap = acc_tr - acc_te
    if gap > .12:
        st.warning(f"Treino {gap:.0%} acima do teste: sinal de **sobreajuste**. Simplifique, regularize ou tenha mais dados.")
    elif acc_tr < .75 and acc_te < .75:
        st.info("Os dois estão baixos: possível **subajuste**. Aumente a complexidade ou escolha outro modelo.")
    else:
        st.success("Treino e teste próximos e razoáveis — boa generalização para este problema.")
    with st.expander("📋 Código equivalente do que você montou"):
        imp = {"Regressão logística": "from sklearn.linear_model import LogisticRegression",
               "KNN": "from sklearn.neighbors import KNeighborsClassifier", "Árvore de decisão": "from sklearn.tree import DecisionTreeClassifier",
               "Random Forest": "from sklearn.ensemble import RandomForestClassifier", "Gradient Boosting": "from sklearn.ensemble import GradientBoostingClassifier",
               "Naive Bayes": "from sklearn.naive_bayes import GaussianNB", "SVM": "from sklearn.svm import SVC",
               "Rede neural (MLP)": "from sklearn.neural_network import MLPClassifier"}[nome_m]
        carrega = ("# X, y = seus dados" if eh2d else f"X, y = {DADOS_REAIS.get(nome_d, load_iris).__name__}(return_X_y=True)")
        pipe = f"make_pipeline(StandardScaler(), {cod})" if escala else cod
        st.code(f"""from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
{imp}
{"from sklearn.datasets import " + DADOS_REAIS.get(nome_d, load_iris).__name__ if not eh2d else ""}

{carrega}
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size={teste}, stratify=y, random_state=0)

modelo = {pipe}
modelo.fit(X_tr, y_tr)
print("treino:", modelo.score(X_tr, y_tr), " teste:", modelo.score(X_te, y_te))
print("CV:", cross_val_score(modelo, X_tr, y_tr, cv=StratifiedKFold(5, shuffle=True, random_state=0)).mean())
""".strip() + "\n", language="python")


LESSON = Lesson(
    id="simulador", trilha="t1", num=15, parte="Parte 5 · Melhorando e juntando tudo",
    titulo="Simulador livre de modelos",
    ideia="Monte qualquer combinação de dados, modelo e hiperparâmetros — e leve o código pronto.",
    duracao="livre", cards=CARDS, lab=lab, lab_titulo="Simulador",
    estados_teste=[{"t115dados": d} for d in ["Círculos", "XOR", "Câncer de mama (2 classes, 30 var.)", "Vinhos (3 classes, 13 var.)",
                                               "Íris (3 classes, 4 var.)", "Dígitos 8×8 (10 classes, 64 var.)"]]
                  + [{"t115m": m} for m in MODELOS],
    lab_objetivo='Monte o seu experimento. Dá para fazer três coisas.\n\n- **1 · Dados:** escolha o conjunto (2D simulado ou real). Nos 2D, controle *Pontos* e *Ruído*. *Fração de teste* é quanto fica guardado para o teste.\n- **2 · Modelo:** escolha o algoritmo, ligue ou desligue a padronização e ajuste os hiperparâmetros dele (aparecem logo abaixo).\n- **Resultado:** veja o gráfico, as notas e o aviso de diagnóstico. Abra o “Código equivalente” no fim para levar o código do que você montou.',
    lab_observe='- Compare **Acurácia no treino** com **no teste**: uma diferença grande é sobreajuste. Um aviso aparece quando isso acontece.\n- A **Validação cruzada** (média ± desvio) é mais confiável que uma divisão só.\n- Nos dados 2D, olhe a forma da fronteira de cada modelo: reta (logística), retângulos (árvore), curvas suaves (SVM, KNN).',
    quiz=[
        Q("Treino em 100% e teste em 82%. O diagnóstico mais provável é…", ["Subajuste", "Sobreajuste", "Dados perfeitos", "Escala errada"], 1,
          "Uma grande diferença entre treino e teste indica que o modelo decorou o treino."),
        Q("Qual desses modelos é mais prejudicado por colunas sem padronização?", ["Random Forest", "Árvore de decisão", "KNN", "Gradient Boosting"], 2,
          "O KNN usa distâncias: a coluna de maior escala domina."),
        Q("Para comparar dois modelos de forma mais confiável, você deve olhar…",
          ["Apenas uma divisão treino/teste", "A média e o desvio da validação cruzada", "Só o tempo de treino", "O número de parâmetros"], 1,
          "A validação cruzada reduz a dependência de uma divisão específica."),
        Q("Treino e teste ambos baixos (por exemplo, 60% e 58%). O diagnóstico mais provável é…",
          ["Sobreajuste", "Subajuste (o modelo é simples demais)", "Vazamento de dados", "Excesso de dados"], 1,
          "Se o modelo erra até no treino, ele não conseguiu capturar o padrão."),
    ],
    codigo='''
# O Simulador gera o código do que você montou (veja o painel “Código equivalente”).
# Esqueleto geral de comparação de modelos:
from sklearn.datasets import load_wine
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

X, y = load_wine(return_X_y=True)
cv = StratifiedKFold(5, shuffle=True, random_state=0)
candidatos = {
    "knn": make_pipeline(StandardScaler(), KNeighborsClassifier(7)),
    "random forest": RandomForestClassifier(200, random_state=0),
    "svm": make_pipeline(StandardScaler(), SVC()),
}
for nome, m in candidatos.items():
    s = cross_val_score(m, X, y, cv=cv)
    print(f"{nome:14s} {s.mean():.3f} ± {s.std():.3f}")
''',
)
