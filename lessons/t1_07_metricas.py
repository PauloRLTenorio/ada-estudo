import numpy as np
import streamlit as st
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, mean_absolute_error,
                             mean_squared_error, precision_score, r2_score, recall_score, roc_auc_score, roc_curve)

from core import ml
from core.lesson import Card, Lesson, Q

CARDS = [
    Card("Acertar não basta: depende do erro",
         "Um modelo pode ter 99% de acurácia e ser inútil — por exemplo, se só 1% dos casos são fraude e ele diz “nunca é fraude”. "
         "Escolher a métrica certa é escolher **qual erro custa mais** para o seu problema."),
    Card("Matriz de confusão",
         "É a tabela que cruza o real com o previsto (classe positiva = a que você quer encontrar):\n\n"
         "|  | prevê positivo | prevê negativo |\n|---|---|---|\n| **real positivo** | VP (acerto) | FN (perdeu o caso) |\n| **real negativo** | FP (falso alarme) | VN (acerto) |\n\n"
         "Todas as métricas de classificação saem dessas quatro células.", destaque="FN = perdeu um caso real. FP = alarme falso."),
    Card("Acurácia, precisão e revocação",
         "- **Acurácia** = (VP+VN) / total. Boa quando as classes são equilibradas.\n"
         "- **Precisão** = VP / (VP+FP): *dos que eu marquei como positivo, quantos eram?* Importa quando o falso alarme é caro.\n"
         "- **Revocação (recall)** = VP / (VP+FN): *dos positivos reais, quantos eu achei?* Importa quando perder um caso é caro.\n\n"
         "Precisão e revocação puxam em direções opostas: aumentar uma costuma reduzir a outra.", tipo="formula"),
    Card("F1-score",
         "Resume precisão e revocação em um número, pela **média harmônica**:\n\n"
         "$$F_1=2\\cdot\\frac{\\text{precisão}\\cdot\\text{revocação}}{\\text{precisão}+\\text{revocação}}$$\n\n"
         "A média harmônica é severa: se uma das duas for baixa, o F1 cai muito. Ótimo para classes desbalanceadas.", tipo="formula"),
    Card("Curva ROC e AUC",
         "Variando o **limiar** de 0 a 1, cada valor dá um par (taxa de falsos positivos, taxa de verdadeiros positivos). "
         "A curva desses pares é a **ROC**. A área embaixo dela, a **AUC**, mede o quanto o modelo **ordena** bem positivos acima de negativos, sem depender de um limiar.\n\n"
         "AUC = 0,5 é palpite; AUC = 1 é separação perfeita.",
         destaque="AUC avalia a qualidade do ranking; o limiar escolhe o ponto de operação."),
    Card("Métricas de regressão",
         "- **MAE** — erro absoluto médio: na unidade do alvo, robusto a outliers.\n"
         "- **MSE / RMSE** — erro quadrático (e sua raiz): pune erros grandes.\n"
         "- **MAPE** — erro percentual médio: fácil de comunicar, mas explode perto de zero.\n"
         "- **R²** — fração da variância do alvo explicada pelo modelo (1 = perfeito; 0 = igual a prever a média).", tipo="formula"),
    Card("Escolha pelo custo do erro",
         "Faça a pergunta de negócio antes da técnica: *“o que dói mais, perder um caso ou incomodar alguém à toa?”* "
         "Triagem médica → revocação alta. Aprovação automática de benefício → precisão alta. Dois casos equilibrados → F1 ou AUC.",
         tipo="dica"),
]


def _scores(n, prev, sep, seed=4):
    r = np.random.default_rng(seed)
    npos = max(int(n * prev), 5); nneg = n - npos
    s = np.r_[r.normal(sep, 1, npos), r.normal(0, 1, nneg)]
    p = 1 / (1 + np.exp(-s)); y = np.r_[np.ones(npos), np.zeros(nneg)].astype(int)
    return y, p


def lab():
    t1, t2 = st.tabs(["🎯 Classificação", "📏 Regressão"])
    with t1:
        a, b, c, d = st.columns(4)
        n = a.slider("Exemplos", 200, 3000, 1000, 100, key="t107n")
        prev = b.slider("% de positivos", 1, 50, 20, key="t107p") / 100
        sep = c.slider("Separação das classes", 0.0, 4.0, 1.8, 0.2, key="t107s")
        lim = d.slider("Limiar", 0.05, 0.95, 0.5, 0.05, key="t107l")
        y, p = _scores(n, prev, sep)
        pred = (p >= lim).astype(int)
        cm = confusion_matrix(y, pred, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()
        f, (ax1, ax2) = ml.plt.subplots(1, 2, figsize=(10.5, 4))
        ml.matriz_confusao(ax1, cm[::-1, ::-1], ("Positivo", "Negativo")); ax1.set_title("Matriz de confusão")
        fpr, tpr, th = roc_curve(y, p)
        auc = roc_auc_score(y, p)
        ax2.plot(fpr, tpr, color=ml.VERDE, lw=2.6); ax2.plot([0, 1], [0, 1], color=ml.CINZA, ls="--")
        ax2.scatter([fp / max(fp + tn, 1)], [tp / max(tp + fn, 1)], s=130, color=ml.AMBAR, zorder=5, label="limiar atual")
        ax2.set_xlabel("falsos positivos (taxa)"); ax2.set_ylabel("verdadeiros positivos (taxa)"); ax2.set_title(f"ROC — AUC {auc:.2f}")
        ax2.legend(loc="lower right")
        ml.mostrar(f)
        prec = precision_score(y, pred, zero_division=0); rec = recall_score(y, pred, zero_division=0)
        k = st.columns(5)
        k[0].metric("Acurácia", f"{accuracy_score(y, pred):.1%}")
        k[1].metric("Precisão", f"{prec:.1%}"); k[2].metric("Revocação", f"{rec:.1%}")
        k[3].metric("F1", f"{f1_score(y, pred, zero_division=0):.2f}"); k[4].metric("AUC", f"{auc:.2f}")
        base = 1 - prev
        if accuracy_score(y, pred) > .9 and rec < .4:
            st.warning(f"Repare: a acurácia parece ótima, mas a revocação é baixa. Um modelo que diz sempre “negativo” já acertaria {base:.0%}.")
        st.caption("Mova o limiar: precisão e revocação trocam de lugar; o ponto laranja desliza sobre a curva ROC. A AUC não depende do limiar: ela muda com a separação das classes.")
    with t2:
        a, b, c = st.columns(3)
        ruido = a.slider("Ruído do modelo", 0.5, 10.0, 3.0, 0.5, key="t107rr")
        outl = b.slider("Previsões muito erradas (outliers)", 0, 10, 0, key="t107ro")
        mx = c.slider("Escala do alvo (0 a …)", 10, 500, 100, 10, key="t107rm")
        r = np.random.default_rng(8)
        y = r.uniform(1, mx, 120); pr = y + r.normal(0, ruido, 120)
        if outl:
            idx = r.choice(120, outl, replace=False); pr[idx] += mx * .8
        k = st.columns(5)
        k[0].metric("MAE", f"{mean_absolute_error(y, pr):.2f}")
        k[1].metric("MSE", f"{mean_squared_error(y, pr):.1f}")
        k[2].metric("RMSE", f"{mean_squared_error(y, pr) ** .5:.2f}")
        k[3].metric("MAPE", f"{np.mean(np.abs((y - pr) / y)):.1%}")
        k[4].metric("R²", f"{r2_score(y, pr):.3f}")
        f, ax = ml.fig(5.6, 4)
        ax.scatter(y, pr, s=22, color=ml.VERDE, edgecolor="white"); lim = [0, max(y.max(), pr.max())]
        ax.plot(lim, lim, color=ml.AMBAR, lw=2, ls="--"); ax.set_xlabel("real"); ax.set_ylabel("previsto")
        ml.mostrar(f)
        st.caption("Adicione outliers: RMSE e MSE disparam bem mais que o MAE. Reduza a escala do alvo: o MAPE sobe, porque divide por valores pequenos.")


LESSON = Lesson(
    id="metricas", trilha="t1", num=7, parte="Parte 3 · Classificação e métricas",
    titulo="Métricas de avaliação",
    ideia="Medir bem é decidir qual tipo de erro importa — e escolher a régua certa para ele.",
    duracao="18 min", cards=CARDS, lab=lab, lab_titulo="Laboratório",
    quiz=[
        Q("Uma doença rara afeta 1% das pessoas. Um modelo diz sempre “saudável”. Qual métrica o desmascara?",
          ["Acurácia", "Revocação", "Nenhuma", "Número de linhas"], 1,
          "A acurácia seria 99%, mas a revocação é 0%: nenhum doente é encontrado."),
        Q("Precisão = ?", ["VP / (VP+FN)", "VP / (VP+FP)", "(VP+VN) / total", "VN / (VN+FP)"], 1,
          "Dos que marcou como positivos, quantos realmente eram."),
        Q("Aumentar o limiar de decisão tende a…",
          ["Aumentar a revocação e reduzir a precisão", "Aumentar a precisão e reduzir a revocação",
           "Não alterar nada", "Aumentar a AUC"], 1, "Mais exigente: menos positivos previstos, mais certos, mas perde mais casos reais."),
        Q("A AUC da curva ROC mede…",
          ["O erro em reais", "Quão bem o modelo separa/ordena positivos e negativos independentemente do limiar",
           "A acurácia no limiar 0,5", "O tempo de treino"], 1, "É uma medida de ranking, independente do limiar."),
        Q("Qual métrica de regressão é mais sensível a poucos erros enormes?", ["MAE", "RMSE", "R²", "Nenhuma"], 1,
          "O erro ao quadrado dá muito peso aos erros grandes."),
    ],
    codigo='''
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (classification_report, confusion_matrix, roc_auc_score,
                             precision_recall_fscore_support)

X, y = make_classification(2000, weights=[0.9, 0.1], class_sep=1.0, random_state=0)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, stratify=y, random_state=0)
m = LogisticRegression(max_iter=1000).fit(X_tr, y_tr)
proba = m.predict_proba(X_te)[:, 1]

for limiar in (0.5, 0.2):
    pred = (proba >= limiar).astype(int)
    print("limiar", limiar)
    print(confusion_matrix(y_te, pred))
    print(classification_report(y_te, pred, digits=3))
print("AUC:", roc_auc_score(y_te, proba))
''',
)
