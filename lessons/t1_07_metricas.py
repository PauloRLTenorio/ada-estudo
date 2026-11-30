import numpy as np
import streamlit as st
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, mean_absolute_error,
                             mean_squared_error, precision_score, r2_score, recall_score, roc_auc_score, roc_curve)

from core import ml
from core.lesson import Card, Lesson, Q

CARDS = [
    Card("Acertar não basta",
         "Imagine um banco em que só **1% das transações** são fraude. Um modelo que diz “nunca é fraude” acerta **99%** das vezes e não serve para nada, "
         "porque não pega nenhuma fraude.\n\n"
         "Escolher a **métrica** certa (a régua de avaliação) é escolher **qual erro custa mais** para o seu problema.",
         destaque="Uma nota alta pode esconder um modelo inútil."),
    Card("Matriz de confusão",
         "É uma tabela que cruza o que era **real** com o que o modelo **previu**. A classe **positiva** é a que você quer encontrar (a fraude, a doença).\n\n"
         "|  | prevê positivo | prevê negativo |\n|---|---|---|\n| **real positivo** | VP (acerto) | FN (perdeu o caso) |\n| **real negativo** | FP (falso alarme) | VN (acerto) |\n\n"
         "- **VP** (verdadeiro positivo): era positivo e o modelo disse positivo.\n"
         "- **VN** (verdadeiro negativo): era negativo e o modelo disse negativo.\n"
         "- **FP** (falso positivo): era negativo, mas o modelo disse positivo. É o **alarme falso**.\n"
         "- **FN** (falso negativo): era positivo, mas o modelo disse negativo. É o **caso perdido**.\n\n"
         "Todas as métricas de classificação saem dessas quatro células.", destaque="FN = perdeu um caso real. FP = alarme falso."),
    Card("Acurácia, precisão e revocação",
         "- **Acurácia** = (VP+VN) / total. A porcentagem de acertos. Boa quando as classes são equilibradas.\n"
         "- **Precisão** = VP / (VP+FP). *Dos que eu marquei como positivo, quantos eram?* Importa quando o falso alarme é caro.\n"
         "- **Revocação** (recall) = VP / (VP+FN). *Dos positivos reais, quantos eu achei?* Importa quando perder um caso é caro.\n\n"
         "Exemplo: o modelo marcou 10 fraudes e acertou 8; no total havia 16 fraudes. Precisão = 8/10 = 80%. Revocação = 8/16 = 50%.\n\n"
         "Precisão e revocação puxam em direções opostas: aumentar uma costuma reduzir a outra.", tipo="formula"),
    Card("F1-score: as duas em um número",
         "O **F1** resume precisão e revocação em um número só, pela **média harmônica**:\n\n"
         "$$F_1=2\\cdot\\frac{\\text{precisão}\\cdot\\text{revocação}}{\\text{precisão}+\\text{revocação}}$$\n\n"
         "A média harmônica é severa: se uma das duas for baixa, o F1 cai muito. Por isso é ótimo quando as classes são desbalanceadas.", tipo="formula"),
    Card("Limiar, curva ROC e AUC",
         "Na parada anterior você viu o **limiar**. Se você o move de 0 a 1, o modelo muda o seu comportamento a cada valor: "
         "com limiar baixo ele acha mais positivos (e erra mais alarmes); com limiar alto é mais seletivo.\n\n"
         "A **curva ROC** desenha, para cada limiar, quantos positivos reais o modelo achou (eixo vertical) contra quantos negativos ele marcou por engano (eixo horizontal). "
         "A área embaixo dela é a **AUC**: mede o quanto o modelo **ordena** os positivos acima dos negativos, sem depender de um limiar específico.\n\n"
         "AUC = 0,5 é palpite (a linha tracejada). AUC = 1 é separação perfeita.",
         destaque="AUC mede a qualidade do ranking. O limiar escolhe o ponto de operação."),
    Card("Métricas de regressão",
         "Para prever **números**, as métricas medem o tamanho do erro:\n\n"
         "- **MAE:** erro absoluto médio, na unidade do alvo (robusto a outliers).\n"
         "- **MSE e RMSE:** erro quadrático (e sua raiz quadrada, que volta à unidade do alvo). Punem muito os erros grandes.\n"
         "- **MAPE:** erro percentual médio. Fácil de comunicar, mas explode quando o valor real é perto de zero.\n"
         "- **R²:** fração da variação do alvo explicada pelo modelo (1 = perfeito; 0 = igual a prever a média).", tipo="formula"),
    Card("Escolha pelo custo do erro",
         "Faça a pergunta de negócio antes da técnica: *“o que dói mais, perder um caso ou incomodar alguém à toa?”*\n\n"
         "- Triagem médica: **revocação** alta (não perder doentes).\n"
         "- Aprovação automática de um benefício: **precisão** alta (não aprovar indevido).\n"
         "- Os dois importam: **F1** ou **AUC**.",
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
        n = a.slider("Exemplos", 200, 3000, 1000, 100, key="t107n", help="Quantos casos existem.")
        prev = b.slider("% de positivos", 1, 50, 20, key="t107p", help="Que porcentagem dos casos é do tipo raro que queremos achar.") / 100
        sep = c.slider("Separação das classes", 0.0, 4.0, 1.8, 0.2, key="t107s", help="Quanto os dois tipos de caso se diferenciam. 0 = impossível distinguir.")
        lim = d.slider("Limiar", 0.05, 0.95, 0.5, 0.05, key="t107l", help="A partir desta probabilidade o modelo diz “positivo”.")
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
        ruido = a.slider("Ruído do modelo", 0.5, 10.0, 3.0, 0.5, key="t107rr", help="O tamanho dos erros normais do modelo.")
        outl = b.slider("Previsões muito erradas (outliers)", 0, 10, 0, key="t107ro", help="Quantas previsões erram por muito.")
        mx = c.slider("Escala do alvo (0 a …)", 10, 500, 100, 10, key="t107rm", help="O tamanho dos números que o modelo tenta prever.")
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
    lab_objetivo='Há duas abas: uma para classificação e uma para regressão. Os dados são **simulados**, para você controlar o que acontece.\n\n- **Aba 1 (Classificação):** *Exemplos* = quantos casos; *% de positivos* = quantos são do tipo raro (a fraude); *Separação das classes* = o quanto o modelo consegue distinguir os dois tipos; *Limiar* = a partir de qual probabilidade ele diz “positivo”.\n- **Aba 2 (Regressão):** *Ruído do modelo* = o tamanho dos erros normais; *Previsões muito erradas* = quantos erros enormes; *Escala do alvo* = o tamanho dos números a prever.',
    lab_observe='- **Aba 1:** mova o **limiar** e veja a matriz de confusão e a curva ROC mudarem: a precisão sobe quando a revocação cai. O ponto laranja desliza pela curva. Baixe a *% de positivos*: a acurácia fica alta mesmo com revocação baixa (um aviso aparece).\n- **Aba 2:** adicione *previsões muito erradas*: o RMSE e o MSE disparam, o MAE sobe pouco. Reduza a *escala do alvo*: o MAPE cresce, porque divide por valores pequenos.',
    quiz=[
        Q("Uma doença rara afeta 1% das pessoas. Um modelo diz sempre “saudável”. Qual métrica mostra que ele não serve?",
          ["Acurácia", "Revocação", "Nenhuma", "Número de linhas"], 1,
          "A acurácia seria 99%, mas a revocação é 0%: nenhum doente é encontrado."),
        Q("O modelo marcou 10 fraudes e acertou 8. Havia 16 fraudes no total. Qual é a precisão?",
          ["50%", "80%", "62,5%", "16%"], 1,
          "Precisão = VP / (VP+FP) = 8 / 10 = 80%. (A revocação seria 8 / 16 = 50%.)"),
        Q("Aumentar o limiar de decisão tende a…",
          ["Aumentar a revocação e reduzir a precisão", "Aumentar a precisão e reduzir a revocação",
           "Não alterar nada", "Aumentar a AUC"], 1, "O modelo fica mais exigente: marca menos positivos e acerta mais deles, mas perde mais casos reais."),
        Q("A AUC da curva ROC mede…",
          ["O erro em reais", "Quão bem o modelo ordena positivos acima de negativos, independentemente do limiar",
           "A acurácia no limiar 0,5", "O tempo de treino"], 1, "É uma medida de ranking, independente do limiar."),
        Q("Qual métrica de regressão é mais sensível a poucos erros enormes?", ["MAE", "RMSE", "Nenhuma", "Todas igual"], 1,
          "O erro ao quadrado dá muito peso aos erros grandes."),
    ],
    codigo='''
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

# Dados desbalanceados: 90% de uma classe e 10% da outra (a "fraude")
X, y = make_classification(2000, weights=[0.9, 0.1], class_sep=1.0, random_state=0)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, stratify=y, random_state=0)
m = LogisticRegression(max_iter=1000).fit(X_tr, y_tr)
proba = m.predict_proba(X_te)[:, 1]             # probabilidade da classe positiva

# Compara dois limiares: o padrão (0,5) e um mais sensível (0,2)
for limiar in (0.5, 0.2):
    pred = (proba >= limiar).astype(int)
    print("limiar", limiar)
    print(confusion_matrix(y_te, pred))                  # a matriz de confusão
    print(classification_report(y_te, pred, digits=3))   # precisão, revocação e F1
print("AUC:", roc_auc_score(y_te, proba))                # qualidade do ranking, sem depender do limiar
''',
)
