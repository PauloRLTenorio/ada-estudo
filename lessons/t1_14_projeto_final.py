import numpy as np
import pandas as pd
import streamlit as st
from sklearn.datasets import load_breast_cancer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_score, recall_score, roc_auc_score, roc_curve
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from core import ml
from core.lesson import Card, Lesson, Q

CARDS = [
    Card("Juntando tudo",
         "Esta parada junta as peças anteriores em um **projeto completo**, do mesmo jeito que você faria no trabalho. "
         "Os dados são uma base pública de **tumores de mama** (569 exames, 30 medidas por exame), usada aqui **só para estudo**, nunca para decidir nada de saúde.\n\n"
         "O roteiro tem 6 etapas, e o projeto guiado do laboratório percorre as principais.",
         destaque="Um projeto de dados é uma sequência de decisões, não só um modelo."),
    Card("1 · Formular o problema",
         "Antes de tocar nos dados, responda: *o que quero prever e qual erro dói mais?* Aqui, a classe positiva é **tumor maligno**. "
         "Deixar passar um maligno (falso negativo) é muito pior do que pedir um exame a mais (falso positivo). "
         "Então vamos priorizar a **revocação** (achar os malignos), sem esquecer a precisão (parada 7).",
         tipo="dica"),
    Card("2 · Conhecer os dados",
         "Olhe o formato, os tipos, os valores ausentes, o **balanceamento** do alvo e a escala das colunas. "
         "Aqui: sem valores nulos, cerca de 63% benignos e 37% malignos (levemente desbalanceado), e colunas em escalas diferentes, então vamos **padronizar** (parada 5)."),
    Card("3 · Separar antes de tudo",
         "Divida em **treino e teste** (estratificado) logo no início e deixe o teste trancado. Todo o resto (comparar modelos, afinar ajustes) usa **validação cruzada dentro do treino** (parada 8).",
         tipo="cuidado"),
    Card("4 · Baseline e comparação",
         "Comece com um **baseline**: um modelo “bobo” (aqui, prever sempre a classe mais comum). Qualquer modelo útil precisa **vencê-lo**. "
         "Depois compare os candidatos por validação cruzada, olhando média e desvio, dentro de **pipelines** com padronização quando for preciso."),
    Card("5 · Afinar e confirmar",
         "Escolha o melhor candidato e afine os hiperparâmetros com `GridSearchCV` (parada 13). Só então use o **teste, uma única vez**, e olhe: "
         "a matriz de confusão, a curva ROC e a AUC, e o efeito do **limiar** (paradas 6 e 7).",
         destaque="Teste usado uma vez = nota honesta."),
    Card("6 · Explicar e entregar",
         "Um modelo que ninguém entende não vira decisão. Mostre **quais colunas pesam**, descreva limites e riscos, e entregue o pipeline salvo "
         "(com a biblioteca `joblib`), junto do limiar escolhido e de um plano para acompanhar o modelo depois. No laboratório, você faz esse caminho na prática.", tipo="ideia"),
]


@st.cache_data(show_spinner=False)
def _dados():
    d = load_breast_cancer(as_frame=True)
    X = d.data.copy(); y = (1 - d.target).rename("maligno")  # 1 = maligno (classe de interesse)
    return X, y


@st.cache_data(show_spinner=False)
def _split():
    X, y = _dados()
    return train_test_split(X, y, test_size=.25, stratify=y, random_state=42)


def _candidato(nome):
    return {"Baseline (classe mais comum)": DummyClassifier(strategy="most_frequent"),
            "Regressão logística": make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)),
            "KNN": make_pipeline(StandardScaler(), KNeighborsClassifier(7)),
            "Random Forest": RandomForestClassifier(200, random_state=0),
            "Gradient Boosting": GradientBoostingClassifier(random_state=0)}[nome]


@st.cache_data(show_spinner="Validando modelos…")
def _comparar(nomes):
    Xt, _, yt, _ = _split()
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    return {n: cross_val_score(_candidato(n), Xt, yt, cv=cv, scoring="recall") for n in nomes}


@st.cache_resource(show_spinner="Afinando hiperparâmetros…")
def _final(qual):
    Xt, _, yt, _ = _split()
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    if qual == "Regressão logística":
        pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)); grade = {"logisticregression__C": [0.01, 0.1, 1, 10, 100]}
    elif qual == "Random Forest":
        pipe = RandomForestClassifier(random_state=0); grade = {"n_estimators": [100, 300], "max_depth": [4, 8, None], "min_samples_leaf": [1, 3]}
    else:
        pipe = GradientBoostingClassifier(random_state=0); grade = {"n_estimators": [100, 200], "learning_rate": [0.03, 0.1], "max_depth": [2, 3]}
    return GridSearchCV(pipe, grade, cv=cv, scoring="roc_auc").fit(Xt, yt)


def lab():
    X, y = _dados(); Xt, Xe, yt, ye = _split()
    passo = st.segmented_control("Passo do projeto", ["① Dados", "② Comparar", "③ Afinar", "④ Teste final", "⑤ Usar o modelo"],
                                 default="① Dados", key="t114passo") or "① Dados"
    st.write("")
    if passo == "① Dados":
        c1, c2, c3 = st.columns(3)
        c1.metric("Exames (linhas)", X.shape[0]); c2.metric("Medidas (colunas)", X.shape[1])
        c3.metric("Malignos", f"{y.mean():.0%}")
        st.dataframe(X.head(8).round(2), width="stretch")
        f, (ax1, ax2) = ml.plt.subplots(1, 2, figsize=(10.5, 3.6))
        ax1.bar(["benigno", "maligno"], [(y == 0).sum(), (y == 1).sum()], color=[ml.VERDE, ml.ROSA]); ax1.set_title("Balanceamento do alvo")
        col = st.session_state.get("t114col", "mean radius")
        for k, cor, nome in [(0, ml.VERDE, "benigno"), (1, ml.ROSA, "maligno")]:
            ax2.hist(X.loc[y == k, col], bins=20, alpha=.65, color=cor, label=nome)
        ax2.legend(); ax2.set_title(f"Distribuição de “{col}” por classe")
        ml.mostrar(f)
        st.selectbox("Variável para a distribuição", list(X.columns), index=0, key="t114col", help="Escolha uma das 30 medidas para ver como ela difere entre benignos e malignos.")
        st.caption("Sem nulos e com separação visível em várias medidas — bom sinal. Note as escalas (veja a tabela): vamos padronizar.")
    elif passo == "② Comparar":
        escolha = st.multiselect("Candidatos", ["Baseline (classe mais comum)", "Regressão logística", "KNN", "Random Forest", "Gradient Boosting"],
                                 default=["Baseline (classe mais comum)", "Regressão logística", "Random Forest"], key="t114cand")
        if escolha:
            res = _comparar(tuple(escolha))
            f, ax = ml.fig(8, 3.8)
            ax.boxplot([res[n] for n in escolha], vert=False, patch_artist=True,
                       boxprops=dict(facecolor="#cfe9e5", edgecolor=ml.VERDE), medianprops=dict(color=ml.AMBAR, lw=2.4))
            ax.set_yticklabels(escolha); ax.set_xlabel("revocação (validação cruzada, 5 folds) — classe maligno"); ax.set_xlim(0, 1.02)
            ml.mostrar(f)
            tab = pd.DataFrame({"média": {n: res[n].mean() for n in escolha}, "desvio": {n: res[n].std() for n in escolha}}).round(3)
            st.dataframe(tab, width="stretch")
            st.caption("O baseline tem revocação 0: nunca prevê maligno. Qualquer candidato razoável precisa superá-lo com folga; compare média **e** desvio.")
    elif passo == "③ Afinar":
        qual = st.selectbox("Modelo a afinar", ["Regressão logística", "Random Forest", "Gradient Boosting"], key="t114afinar")
        b = _final(qual)
        k1, k2 = st.columns(2)
        k1.metric("Melhor AUC (CV, treino)", f"{b.best_score_:.3f}"); k2.metric("Combinações testadas", len(b.cv_results_["params"]))
        st.json({k.split("__")[-1]: v for k, v in b.best_params_.items()})
        res = pd.DataFrame(b.cv_results_)[["params", "mean_test_score", "std_test_score", "rank_test_score"]].sort_values("rank_test_score").head(8)
        res["params"] = res["params"].astype(str)
        st.dataframe(res.round(4), width="stretch", hide_index=True)
        st.caption("Busca feita só no treino, com validação cruzada. O teste continua intocado.")
    elif passo == "④ Teste final":
        qual = st.selectbox("Modelo", ["Regressão logística", "Random Forest", "Gradient Boosting"], key="t114teste")
        b = _final(qual); prob = b.predict_proba(Xe)[:, 1]
        lim = st.slider("Limiar para chamar de “maligno”", 0.05, 0.95, 0.5, 0.05, key="t114lim", help="A partir desta probabilidade o modelo diz “maligno”.")
        pred = (prob >= lim).astype(int); cm = confusion_matrix(ye, pred, labels=[1, 0])
        f, (ax1, ax2) = ml.plt.subplots(1, 2, figsize=(10.5, 4))
        ml.matriz_confusao(ax1, cm, ("maligno", "benigno")); ax1.set_title("Matriz de confusão (teste)")
        fpr, tpr, _ = roc_curve(ye, prob)
        ax2.plot(fpr, tpr, color=ml.VERDE, lw=2.6); ax2.plot([0, 1], [0, 1], color=ml.CINZA, ls="--")
        tp, fn, fp, tn = cm.ravel()
        ax2.scatter([fp / max(fp + tn, 1)], [tp / max(tp + fn, 1)], s=130, color=ml.AMBAR, zorder=5)
        ax2.set_title(f"ROC — AUC {roc_auc_score(ye, prob):.3f}"); ax2.set_xlabel("falsos positivos"); ax2.set_ylabel("verdadeiros positivos")
        ml.mostrar(f)
        k = st.columns(4)
        k[0].metric("Revocação (malignos achados)", f"{recall_score(ye, pred):.1%}"); k[1].metric("Precisão", f"{precision_score(ye, pred, zero_division=0):.1%}")
        k[2].metric("Malignos perdidos (FN)", int(fn)); k[3].metric("Alarmes falsos (FP)", int(fp))
        st.caption("Desça o limiar: os malignos perdidos caem, e os alarmes falsos sobem. Essa escolha é do problema, não do algoritmo.")
    else:
        qual = "Regressão logística"
        b = _final(qual)
        st.markdown("Ajuste as 6 medidas mais influentes; as demais ficam na mediana do treino. "
                    "⚠️ **Demonstração didática**: não é um instrumento de diagnóstico.")
        top = ["worst concave points", "worst perimeter", "worst radius", "mean concave points", "worst area", "mean texture"]
        base = Xt.median()
        cols = st.columns(3); entrada = base.copy()
        for i, nome in enumerate(top):
            lo, hi = float(Xt[nome].min()), float(Xt[nome].max())
            entrada[nome] = cols[i % 3].slider(nome, lo, hi, float(base[nome]), (hi - lo) / 100, key=f"t114u{i}")
        p = float(b.predict_proba(entrada.to_frame().T)[0, 1])
        g, ax = ml.fig(7, 1.2)
        ax.barh([0], [p], color=ml.ROSA if p >= .5 else ml.VERDE); ax.set_xlim(0, 1); ax.set_yticks([]); ax.axvline(.5, color="#1d2b2a", lw=1)
        ax.set_xlabel("probabilidade estimada de “maligno”")
        ml.mostrar(g)
        st.metric("Probabilidade", f"{p:.1%}")


LESSON = Lesson(
    id="projeto-final", trilha="t1", num=14, parte="Parte 5 · Melhorando e juntando tudo",
    titulo="Projeto de ponta a ponta: do dado ao modelo pronto",
    ideia="Todo o caminho em uma parada: problema, dados, baseline, comparação, ajuste, teste final e uso.",
    duracao="25 min", cards=CARDS, lab=lab, lab_titulo="Projeto guiado",
    estados_teste=[{"t114passo": p} for p in ["② Comparar", "③ Afinar", "④ Teste final", "⑤ Usar o modelo"]],
    lab_objetivo='O laboratório é um **projeto guiado em 5 passos**. Percorra na ordem pelos botões no alto: ① Dados, ② Comparar, ③ Afinar, ④ Teste final, ⑤ Usar o modelo.\n\n- **① Dados:** explore a tabela e escolha uma coluna para ver como ela se distribui em cada classe.\n- **② Comparar:** escolha candidatos e compare as notas deles na validação cruzada.\n- **③ Afinar:** escolha um modelo e veja a melhor combinação de hiperparâmetros.\n- **④ Teste final:** use o teste **uma vez**, e mova o limiar.\n- **⑤ Usar o modelo:** ajuste as medidas de um exame e veja a probabilidade.',
    lab_observe='- **②:** o baseline tem revocação 0 (nunca prevê maligno). Os candidatos precisam superá-lo com folga. Compare a média **e** o desvio.\n- **④:** desça o limiar e veja os “malignos perdidos” caírem e os “alarmes falsos” subirem. Essa escolha é do problema, não do algoritmo.\n- **⑤:** é só uma **demonstração**. Não serve para diagnóstico de verdade.',
    quiz=[
        Q("Por que começar com um baseline?",
          ["Para poupar tempo de treino", "Para saber qual a nota mínima que um modelo útil precisa superar", "Porque é obrigatório", "Para escolher o limiar"], 1,
          "Sem uma referência simples, você não sabe se o modelo complexo agregou algo."),
        Q("Em que momento o conjunto de teste deve ser usado?",
          ["A cada comparação de modelos", "Uma única vez, no fim", "Antes de dividir os dados", "Nunca"], 1,
          "Só assim a nota final é uma estimativa honesta."),
        Q("Em um exame de triagem de doença grave, qual erro priorizar reduzir?",
          ["Falsos positivos", "Falsos negativos", "Nenhum", "Os dois igualmente, sempre"], 1,
          "Deixar passar um caso real costuma ser mais grave. Por isso se busca revocação alta, aceitando mais alarmes falsos."),
        Q("O que o Pipeline garante neste projeto?",
          ["Que o modelo acerte 100%", "Que a padronização e o modelo sejam ajustados juntos, sem vazamento, em cada fold", "Mais colunas", "Menos dados"], 1,
          "Pré-processamento e modelo viram uma unidade só, refeita corretamente a cada rodada de validação."),
    ],
    codigo='''
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.metrics import classification_report, roc_auc_score
import joblib

# Dados: exames de câncer de mama. Invertemos o alvo para que 1 = maligno (o que queremos achar)
X, y = load_breast_cancer(return_X_y=True)
y = 1 - y
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)   # o teste fica trancado
cv = StratifiedKFold(5, shuffle=True, random_state=0)

# Baseline (modelo "bobo": sempre a classe mais comum) e o modelo candidato (pipeline com padronização)
print("baseline:", cross_val_score(DummyClassifier(strategy="most_frequent"), X_tr, y_tr, cv=cv, scoring="recall").mean())
pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))

# Afina o hiperparâmetro C só com o treino (validação cruzada)
busca = GridSearchCV(pipe, {"logisticregression__C": [0.01, 0.1, 1, 10, 100]}, cv=cv, scoring="roc_auc").fit(X_tr, y_tr)
print("melhor:", busca.best_params_, round(busca.best_score_, 3))

# Teste: usado uma única vez, no fim
proba = busca.predict_proba(X_te)[:, 1]
print("AUC teste:", round(roc_auc_score(y_te, proba), 3))
print(classification_report(y_te, (proba >= 0.4).astype(int)))   # limiar escolhido pelo custo do erro (menor que 0,5)

joblib.dump(busca.best_estimator_, "modelo.joblib")             # salva o pipeline para entregar
''',
)
