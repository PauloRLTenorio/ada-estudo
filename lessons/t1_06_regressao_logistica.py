import numpy as np
import streamlit as st
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from core import ml
from core.lesson import Card, Lesson, Q

CARDS = [
    Card("De número para categoria",
         "Você já viu a regressão linear, que prevê um **número**. Agora o desafio é prever uma **categoria**, como “o cliente vai cancelar?” (sim ou não).\n\n"
         "A **regressão logística** faz isso, apesar do nome. Em vez de devolver direto “sim” ou “não”, ela estima a **probabilidade** de o exemplo "
         "pertencer à classe positiva. Por exemplo: “este cliente tem **80%** de chance de cancelar”.\n\n"
         "Por que não usar a reta da regressão linear? Porque uma reta passa de 1 e fica abaixo de 0, e probabilidade não pode ser 130% nem −20%.",
         destaque="Regressão logística classifica: ela entrega uma probabilidade entre 0 e 1."),
    Card("A sigmoide: transformar a conta em probabilidade",
         "O modelo primeiro faz uma conta como na regressão linear, uma “nota” $z=\\beta_0+\\beta_1x_1+\\dots$ (que pode ser qualquer número). "
         "Depois a **função sigmoide** (ou logística) **espreme** essa nota entre 0 e 1:\n\n"
         "$$p=\\sigma(z)=\\frac{1}{1+e^{-z}}$$\n\n"
         "- $z$ muito positivo: $p$ perto de 1.\n"
         "- $z$ muito negativo: $p$ perto de 0.\n"
         "- $z = 0$: $p = 0{,}5$ (o modelo está em dúvida).\n\n"
         "O desenho dela é um “S”. A fronteira entre as classes fica onde $z=0$: uma reta (ou um plano) no espaço das variáveis.", tipo="formula"),
    Card("Da probabilidade à decisão: o limiar",
         "O modelo entrega probabilidades, e **você** decide o **limiar**: a probabilidade a partir da qual diz “sim”. "
         "O padrão é 0,5, mas ele pode (e muitas vezes deve) mudar:\n\n"
         "- Detectar fraude ou doença: limiar **menor** (por exemplo 0,2). Você aceita mais alarmes falsos para não perder casos.\n"
         "- Aprovar um crédito caro: limiar **maior**. Você só age quando tem muita certeza.\n\n"
         "Essa escolha é do negócio, e as métricas da próxima parada ajudam a fazê-la.",
         destaque="O limiar não muda o modelo. Muda o que você faz com as probabilidades."),
    Card("Como ele aprende: punir quem erra com confiança",
         "Para aprender, o modelo precisa de um **custo** a minimizar (como o MSE na regressão linear). Aqui ele se chama **log loss**: "
         "ele pune **pouco** quem erra com dúvida e **muito** quem erra com **muita confiança** (disse 99% de chance e estava errado).\n\n"
         "$$J=-\\frac{1}{n}\\sum_i \\big[y_i\\log p_i+(1-y_i)\\log(1-p_i)\\big]$$\n\n"
         "Você não precisa decorar a fórmula. Basta saber que o ajuste é iterativo, com passos como os do gradiente descendente.", tipo="formula"),
    Card("Lendo os coeficientes",
         "Cada coeficiente $\\beta_j$ conta como a coluna $x_j$ mexe na previsão:\n\n"
         "- $\\beta_j$ **positivo**: quando $x_j$ sobe, a probabilidade da classe positiva **sobe**.\n"
         "- $\\beta_j$ **negativo**: quando $x_j$ sobe, a probabilidade **cai**.\n"
         "- Com as colunas **padronizadas**, um $|\\beta_j|$ maior indica uma coluna mais influente.\n\n"
         "Para quem quiser ir além: $e^{\\beta_j}$ é o fator pelo qual as **chances** (odds) se multiplicam quando $x_j$ sobe uma unidade."),
    Card("Regularização na logística: o parâmetro C",
         "Lembra da regularização (parada 5)? A regressão logística também pode ser punida por ter coeficientes grandes demais. "
         "No scikit-learn, essa força é controlada por **`C`**, que é o **inverso**: **`C` pequeno = regularização forte = modelo mais simples e cauteloso**; `C` grande = quase sem regularização.",
         tipo="dica",
         destaque="C pequeno: modelo cauteloso. C grande: modelo que se agarra aos dados."),
    Card("Onde é usada",
         "Quando o alvo tem **duas classes** (sim/não), é a **regressão logística binária**. Para **mais de duas classes**, existe a versão **multinomial**.\n\n"
         "Aplicações clássicas: risco de crédito, cancelamento de clientes, apoio a diagnósticos, filtro de spam. "
         "É rápida, funciona bem como primeiro modelo e é fácil de explicar.", tipo="dica"),
]


def lab():
    t1, t2 = st.tabs(["🗺️ Mapa de probabilidades", "〰️ A sigmoide"])
    with t1:
        a, b, c = st.columns(3)
        nome = a.selectbox("Dados", ["Blocos", "Linear", "Luas"], key="t106d", help="A forma dos pontos: dois montes, separáveis por reta, ou duas meias-luas entrelaçadas.")
        C = b.select_slider("C (inverso da regularização)", [0.001, 0.01, 0.1, 1, 10, 100], value=1, key="t106c", help="Pequeno: modelo mais cauteloso. Grande: modelo mais solto.")
        lim = c.slider("Limiar de decisão", 0.05, 0.95, 0.5, 0.05, key="t106l", help="Acima desta probabilidade o modelo diz “classe 1”.")
        X, y = ml.dados2d(nome, 300, .35)
        Xt, Xe, yt, ye = train_test_split(X, y, test_size=.3, random_state=1, stratify=y)
        m = LogisticRegression(C=C).fit(Xt, yt)
        gx, gy = ml.malha(X, .04)
        P = m.predict_proba(np.c_[gx.ravel(), gy.ravel()])[:, 1].reshape(gx.shape)
        f, ax = ml.fig(7, 4.4)
        cs = ax.contourf(gx, gy, P, levels=np.linspace(0, 1, 11), cmap="BrBG_r", alpha=.55)
        ax.contour(gx, gy, P, levels=[lim], colors="#1d2b2a", linewidths=2.4)
        for k in (0, 1):
            ax.scatter(Xe[ye == k, 0], Xe[ye == k, 1], s=28, color=ml.CLASSES[k], edgecolor="white", label=f"teste classe {k}")
        f.colorbar(cs, ax=ax, label="P(classe 1)"); ax.legend(loc="lower right"); ax.grid(False)
        ml.mostrar(f)
        pred = (m.predict_proba(Xe)[:, 1] >= lim).astype(int)
        k1, k2, k3 = st.columns(3)
        k1.metric("Acurácia no teste", f"{(pred == ye).mean():.0%}")
        k2.metric("Classe 1 prevista", f"{pred.sum()} de {len(ye)}")
        k3.metric("Coeficientes", f"{m.coef_[0][0]:.2f} , {m.coef_[0][1]:.2f}")
        st.caption("A linha preta é onde P = limiar. Mexa no limiar e veja a fronteira andar; com `C` pequeno o modelo fica mais cauteloso (cores mais suaves).")
    with t2:
        c1, c2 = st.columns(2)
        w = c1.slider("Peso (β1)", -4.0, 4.0, 1.5, 0.1, key="t106w", help="Inclinação do “S”: quanto o x influencia a probabilidade.")
        b0 = c2.slider("Viés (β0)", -4.0, 4.0, 0.0, 0.1, key="t106b", help="Desloca o “S” para a esquerda ou para a direita.")
        z = np.linspace(-6, 6, 300) / 1
        x = np.linspace(-6, 6, 300)
        p = 1 / (1 + np.exp(-(b0 + w * x)))
        f, ax = ml.fig(7, 3.6)
        ax.plot(x, p, color=ml.AMBAR, lw=3); ax.axhline(.5, color=ml.CINZA, ls="--")
        if abs(w) > 1e-6:
            ax.axvline(-b0 / w, color=ml.VERDE, lw=1.6, ls=":", label=f"x onde P=0,5 → {-b0 / w:.2f}")
            ax.legend()
        ax.set_xlabel("x"); ax.set_ylabel("P(y=1)"); ax.set_ylim(-.02, 1.02)
        ml.mostrar(f)
        st.caption("Peso grande → transição abrupta (modelo “seguro”). Peso perto de 0 → probabilidades tímidas. O viés desloca a curva.")


LESSON = Lesson(
    id="regressao-logistica", trilha="t1", num=6, parte="Parte 3 · Classificação e métricas",
    titulo="Regressão logística",
    ideia="Transformar uma conta linear em probabilidade e a probabilidade em decisão.",
    duracao="15 min", cards=CARDS, lab=lab, lab_titulo="Laboratório",
    lab_objetivo='A regressão logística entrega uma **probabilidade** para cada ponto. Aqui você vê isso em duas abas.\n\n- **Aba 1:** o mapa colorido mostra a probabilidade da classe 1 em cada região. A linha preta é o limiar. *Dados* escolhe a forma dos pontos (*Blocos*: dois montes; *Linear*: separáveis por reta; *Luas*: duas meias-luas entrelaçadas). *C* controla a regularização. *Limiar* escolhe onde a linha preta fica.\n- **Aba 2:** a sigmoide sozinha. *Peso* (β1) é a inclinação do “S” e *Viés* (β0) o desloca para os lados.',
    lab_observe='- **Aba 1:** mude o limiar e veja a linha preta andar: o modelo é o mesmo, só a decisão muda. Nas *Luas*, uma reta não separa bem, e a acurácia cai. Com *C* pequeno, as cores ficam mais suaves (o modelo fica mais cauteloso).\n- **Aba 2:** peso grande deixa a transição brusca (modelo “seguro”). Peso perto de zero dá probabilidades tímidas. O viés só desloca o “S”.',
    quiz=[
        Q("Qual é a saída da função sigmoide?", ["Qualquer número real", "Um valor entre 0 e 1", "Um número inteiro", "Sempre 0 ou 1"], 1,
          "A sigmoide transforma qualquer nota z em um número entre 0 e 1, que pode ser lido como probabilidade."),
        Q("O modelo diz que um cliente tem 80% de chance de cancelar, e o limiar é 0,5. Qual é a previsão final?",
          ["Não cancela", "Cancela", "O modelo não consegue prever", "Depende do coeficiente"], 1,
          "0,8 é maior que o limiar 0,5, então a previsão é a classe positiva: cancela."),
        Q("Em um detector de fraude, você prefere capturar mais casos mesmo com mais alarmes falsos. O que faz com o limiar?",
          ["Aumenta para 0,9", "Diminui (por exemplo, para 0,2)", "Mantém sempre 0,5", "Remove o limiar"], 1,
          "Limiar menor classifica mais exemplos como positivos: capturam-se mais casos, mas há mais falsos alarmes."),
        Q("No scikit-learn, um valor PEQUENO de `C` significa…",
          ["Regularização fraca", "Regularização forte", "Sem regularização", "Mais classes"], 1, "`C` é o inverso da força da regularização."),
        Q("A regressão logística é usada principalmente para…",
          ["Prever números (regressão)", "Classificar em categorias", "Agrupar sem respostas", "Reduzir o número de colunas"], 1, "Apesar do nome, é um classificador."),
    ],
    codigo='''
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

# Dados de exemplo com 2 colunas e 2 classes
X, y = make_classification(500, n_features=2, n_redundant=0, n_informative=2, random_state=0)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, stratify=y, random_state=0)

# Treina a regressão logística (C=1 é a regularização padrão)
m = LogisticRegression(C=1.0).fit(X_tr, y_tr)

# predict_proba devolve a probabilidade de cada classe; [:, 1] pega a da classe positiva
proba = m.predict_proba(X_te)[:, 1]
pred_05 = (proba >= 0.5).astype(int)          # limiar padrão: 0,5
pred_03 = (proba >= 0.3).astype(int)          # limiar mais sensível: marca mais positivos
print("coeficientes:", m.coef_, "intercepto:", m.intercept_)
print("positivos com limiar 0,5:", pred_05.sum(), "  com limiar 0,3:", pred_03.sum())
''',
)
