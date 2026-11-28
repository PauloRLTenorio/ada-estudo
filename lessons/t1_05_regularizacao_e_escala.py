import numpy as np
import streamlit as st
from sklearn.datasets import load_diabetes
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, PolynomialFeatures, StandardScaler

from core import ml
from core.lesson import Card, Lesson, Q

CARDS = [
    Card("Por que escalar as variáveis",
         "Se uma variável vai de 0 a 1 e outra de 0 a 100.000, as duas ficam em pesos muito diferentes: "
         "métodos baseados em distância (KNN, SVM) são dominados pela maior, e métodos de gradiente andam em zigue-zague. "
         "E os coeficientes de um modelo linear só são comparáveis se as variáveis estiverem na mesma régua.\n\n"
         "Dois escaladores comuns:\n\n"
         "- **MinMaxScaler**: leva tudo para [0, 1] — $x' = \\frac{x-\\min}{\\max-\\min}$\n"
         "- **StandardScaler**: média 0 e desvio 1 — $x' = \\frac{x-\\mu}{\\sigma}$", tipo="formula",
         destaque="Árvores não precisam de escala; KNN, SVM, regressões regularizadas e redes neurais precisam."),
    Card("Regularização: punir a complexidade",
         "Um modelo linear sobreajusta quando seus coeficientes ficam enormes. A **regularização** muda o objetivo: "
         "em vez de só minimizar o erro, minimiza **erro + penalidade pelo tamanho dos coeficientes**:\n\n"
         "$$\\text{custo} = MSE + \\alpha \\cdot \\text{penalidade}(\\beta)$$\n\n"
         "O hiperparâmetro $\\alpha$ controla a força: $\\alpha=0$ é a regressão comum; quanto maior, mais os coeficientes são contidos."),
    Card("Ridge (L2)",
         "A penalidade é a **soma dos quadrados** dos coeficientes. Ridge **encolhe** todos os coeficientes em direção a zero, "
         "mas dificilmente zera algum. Funciona bem quando muitas variáveis têm um efeito pequeno e quando há **multicolinearidade** (variáveis correlacionadas).",
         tipo="formula"),
    Card("Lasso (L1)",
         "A penalidade é a **soma dos valores absolutos**. O Lasso consegue **zerar coeficientes** — ou seja, faz **seleção de variáveis** automaticamente. "
         "É ótimo para achar quais variáveis realmente importam; com variáveis muito correlacionadas, tende a escolher uma e ignorar as outras.",
         tipo="formula"),
    Card("Elastic Net (L1 + L2)",
         "Mistura as duas penalidades, com um parâmetro `l1_ratio` entre 0 (só Ridge) e 1 (só Lasso). "
         "Combina a seleção do Lasso com a estabilidade do Ridge. É um bom meio-termo quando há muitas variáveis correlacionadas.",
         tipo="formula"),
    Card("Não-linearidade sem sair do linear",
         "“Linear” se refere aos **coeficientes**, não às variáveis. Criando colunas como $x^2$, $x^3$ ou $x_1x_2$ "
         "(`PolynomialFeatures`), a mesma regressão desenha curvas. O preço é o risco de overfitting — que a regularização controla. "
         "Receita comum: polinômio → escalar → modelo regularizado, tudo num `Pipeline`.",
         tipo="dica"),
    Card("Escolhendo α",
         "O $\\alpha$ ideal não se adivinha: testa-se uma grade de valores com **validação cruzada** (`RidgeCV`, `LassoCV`, `GridSearchCV`). "
         "Lembre de padronizar **antes**, dentro do pipeline.", tipo="cuidado"),
]


@st.cache_data(show_spinner=False)
def _diabetes():
    d = load_diabetes()
    return d.data, d.target, list(d.feature_names)


def _fit(nome, alpha, l1r, X, y):
    if nome == "Ridge":
        m = Ridge(alpha=alpha)
    elif nome == "Lasso":
        m = Lasso(alpha=alpha, max_iter=20000)
    elif nome == "Elastic Net":
        m = ElasticNet(alpha=alpha, l1_ratio=l1r, max_iter=20000)
    else:
        m = LinearRegression()
    return m.fit(X, y)


def lab():
    t1, t2, t3 = st.tabs(["🧬 Coeficientes (diabetes)", "📈 Polinômio + regularização", "📐 Escalas"])
    X, y, nomes = _diabetes()
    Xt, Xe, yt, ye = train_test_split(X, y, test_size=.3, random_state=0)
    sc = StandardScaler().fit(Xt); Xt_s, Xe_s = sc.transform(Xt), sc.transform(Xe)
    with t1:
        st.caption("Base pública de diabetes do scikit-learn: 10 variáveis para prever a progressão da doença.")
        a, b, c = st.columns(3)
        nome = a.selectbox("Modelo", ["Regressão comum", "Ridge", "Lasso", "Elastic Net"], index=2, key="t105m")
        la = b.slider("log₁₀(α)", -3.0, 1.5, -0.5, 0.1, key="t105a")
        l1r = c.slider("l1_ratio (Elastic Net)", 0.0, 1.0, 0.5, 0.1, key="t105l", disabled=nome != "Elastic Net")
        alpha = 10 ** la
        m = _fit(nome, alpha, l1r, Xt_s, yt)
        f, (ax1, ax2) = ml.plt.subplots(1, 2, figsize=(10.5, 4))
        cores = [ml.VERDE if v >= 0 else ml.ROSA for v in m.coef_]
        ax1.barh(nomes, m.coef_, color=cores); ax1.axvline(0, color="#1d2b2a", lw=1)
        ax1.set_title(f"Coeficientes — {nome}"); ax1.invert_yaxis()
        alphas = np.logspace(-3, 1.5, 40)
        for j in range(X.shape[1]):
            caminho = [(_fit("Lasso" if nome in ("Lasso",) else ("Ridge" if nome == "Ridge" else "Elastic Net"), a_, l1r, Xt_s, yt).coef_[j]
                        if nome != "Regressão comum" else 0) for a_ in alphas]
            ax2.plot(np.log10(alphas), caminho, lw=1.4, label=nomes[j])
        ax2.axvline(la, color=ml.AMBAR, lw=2); ax2.set_xlabel("log₁₀(α)"); ax2.set_title("Coeficientes × α")
        if nome == "Regressão comum":
            ax2.text(.5, .5, "sem penalidade", transform=ax2.transAxes, ha="center", color=ml.CINZA)
        else:
            ax2.legend(fontsize=7, ncol=2)
        ml.mostrar(f)
        r_tr, r_te = m.score(Xt_s, yt), m.score(Xe_s, ye)
        zeros = int(np.sum(np.abs(m.coef_) < 1e-9))
        k1, k2, k3 = st.columns(3)
        k1.metric("R² treino", f"{r_tr:.3f}"); k2.metric("R² teste", f"{r_te:.3f}"); k3.metric("Coeficientes zerados", zeros)
        st.caption("Aumente α: os coeficientes encolhem. No Lasso, alguns chegam a **exatamente zero** (variáveis descartadas).")
    with t2:
        c1, c2, c3 = st.columns(3)
        grau = c1.slider("Grau do polinômio", 1, 15, 12, key="t105g")
        reg = c2.selectbox("Regularização", ["Nenhuma", "Ridge", "Lasso"], index=1, key="t105rg")
        la2 = c3.slider("log₁₀(α)", -5.0, 1.0, -2.0, 0.25, key="t105a2", disabled=reg == "Nenhuma")
        r = np.random.default_rng(2)
        x = np.sort(r.uniform(0, 1, 25)); yy = np.sin(2 * np.pi * x) + r.normal(0, .25, 25)
        xs = np.linspace(0, 1, 300)
        modelo = {"Nenhuma": LinearRegression(), "Ridge": Ridge(alpha=10 ** la2), "Lasso": Lasso(alpha=10 ** la2, max_iter=50000)}[reg]
        pipe = make_pipeline(PolynomialFeatures(grau, include_bias=False), StandardScaler(), modelo).fit(x[:, None], yy)
        f, ax = ml.fig(7, 3.8)
        ax.scatter(x, yy, s=26, color=ml.VERDE, edgecolor="white", zorder=3)
        ax.plot(xs, np.sin(2 * np.pi * xs), color=ml.CINZA, ls="--", label="verdade")
        ax.plot(xs, pipe.predict(xs[:, None]), color=ml.AMBAR, lw=2.6, label="modelo"); ax.set_ylim(-2.2, 2.2); ax.legend()
        ml.mostrar(f)
        st.caption("Com grau 12 e **sem** regularização, a curva enlouquece. Ligue o Ridge e aumente α: ela se acalma.")
    with t3:
        st.markdown("Duas variáveis em escalas muito diferentes e o efeito de cada escalador:")
        r = np.random.default_rng(1)
        idade = r.normal(40, 10, 200); renda = r.normal(8000, 3000, 200)
        D = np.c_[idade, renda]
        f, axs = ml.plt.subplots(1, 3, figsize=(11, 3.4))
        for ax, (tit, Z) in zip(axs, [("Original", D), ("MinMax [0,1]", MinMaxScaler().fit_transform(D)),
                                       ("Padronizado (μ=0, σ=1)", StandardScaler().fit_transform(D))]):
            ax.scatter(Z[:, 0], Z[:, 1], s=14, color=ml.VERDE, alpha=.7); ax.set_title(tit)
            ax.set_xlabel("idade"); ax.set_ylabel("renda"); ax.set_aspect("auto")
        ml.mostrar(f)
        st.caption("O formato da nuvem não muda — só a régua. Mas para o KNN, na escala original quase só a renda importa.")


LESSON = Lesson(
    id="regularizacao-escala", trilha="t1", num=5, parte="Parte 2 · Regressão",
    titulo="Regularização e escala das variáveis",
    ideia="Domar modelos que tendem ao exagero: encolher coeficientes e colocar as variáveis na mesma régua.",
    duracao="16 min", cards=CARDS, lab=lab, lab_titulo="Laboratório",
    quiz=[
        Q("Qual regularização pode zerar coeficientes e assim selecionar variáveis?",
          ["Ridge (L2)", "Lasso (L1)", "Nenhuma", "StandardScaler"], 1, "A penalidade L1 leva alguns coeficientes a exatamente zero."),
        Q("O que acontece com os coeficientes quando α aumenta?",
          ["Crescem", "São contidos (encolhem)", "Não mudam", "Viram categorias"], 1, "Mais α = penalidade mais forte = coeficientes menores."),
        Q("Qual algoritmo NÃO exige que as variáveis estejam na mesma escala?",
          ["KNN", "SVM", "Árvore de decisão", "Regressão Ridge"], 2, "Árvores dividem por limiares; a escala não altera as divisões."),
        Q("Por que o escalador deve ser ajustado dentro do pipeline/validação cruzada?",
          ["Para o código ficar menor", "Para evitar vazamento de informação do teste", "Porque é obrigatório pelo sklearn", "Para acelerar o treino"], 1,
          "Assim, em cada rodada, ele aprende média/desvio só com o treino daquela rodada."),
    ],
    codigo='''
from sklearn.datasets import load_diabetes
from sklearn.linear_model import RidgeCV, LassoCV
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = load_diabetes(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=0)

ridge = make_pipeline(StandardScaler(), RidgeCV(alphas=[0.01, 0.1, 1, 10, 100])).fit(X_tr, y_tr)
lasso = make_pipeline(StandardScaler(), LassoCV(cv=5, random_state=0)).fit(X_tr, y_tr)
print("R² Ridge:", ridge.score(X_te, y_te), " R² Lasso:", lasso.score(X_te, y_te))
print("coef. Lasso:", lasso[-1].coef_.round(1))   # alguns zeros = seleção de variáveis
''',
)
