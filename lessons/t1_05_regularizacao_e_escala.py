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
    Card("Por que colocar as colunas na mesma régua",
         "Imagine duas colunas: **idade** (de 20 a 60) e **renda** (de 2.000 a 20.000). Os números da renda são centenas de vezes maiores só por causa da unidade. "
         "Muitos modelos acabam dando mais peso a ela sem motivo, e os coeficientes de um modelo linear só podem ser **comparados** se as colunas estiverem na mesma escala.\n\n"
         "A solução é **escalar** (ou padronizar) as colunas antes de treinar. Alguns algoritmos que veremos adiante (como o KNN e o SVM) sofrem muito sem isso. "
         "As árvores de decisão (e as florestas) não precisam.",
         destaque="Escale antes de treinar. Árvores de decisão (e florestas) podem dispensar."),
    Card("Duas réguas comuns",
         "- **MinMaxScaler:** leva tudo para o intervalo de 0 a 1.\n\n"
         "$$x' = \\frac{x-\\min}{\\max-\\min}$$\n\n"
         "- **StandardScaler:** deixa cada coluna com **média 0** e **desvio-padrão 1** (o desvio mede o quanto os valores costumam se afastar da média).\n\n"
         "$$x' = \\frac{x-\\mu}{\\sigma}$$\n\n"
         "O formato da nuvem de pontos não muda. Só a régua muda.", tipo="formula"),
    Card("Regularização: punir a complexidade",
         "Na parada anterior vimos o **overfitting**. Em modelos lineares, ele costuma aparecer com **coeficientes enormes**, que fazem a curva dar saltos para acompanhar o ruído.\n\n"
         "A **regularização** muda o objetivo do treino. Em vez de só minimizar o erro, o modelo minimiza **erro + uma penalidade pelo tamanho dos coeficientes**:\n\n"
         "$$\\text{custo} = MSE + \\alpha \\cdot \\text{penalidade}(\\beta)$$\n\n"
         "O $\\alpha$ é um **hiperparâmetro**: um botão que **você** escolhe antes do treino. Com $\\alpha=0$ é a regressão comum. Quanto maior, mais os coeficientes são contidos.",
         destaque="α maior = penalidade mais forte = modelo mais simples."),
    Card("Ridge (penalidade L2)",
         "No **Ridge**, a penalidade é a **soma dos quadrados** dos coeficientes. Ele **encolhe todos os coeficientes** em direção a zero, mas dificilmente zera algum. "
         "Funciona bem quando muitas colunas têm um efeito pequeno e quando há **multicolinearidade**, ou seja, colunas muito parecidas entre si (como área em m² e área em pés²).",
         tipo="formula"),
    Card("Lasso (L1) e Elastic Net",
         "No **Lasso**, a penalidade é a **soma dos valores absolutos**. Ele consegue levar alguns coeficientes a **exatamente zero**, e isso é como **descartar colunas**: "
         "faz **seleção de variáveis** automaticamente. Com colunas muito parecidas, tende a escolher uma e ignorar as outras.\n\n"
         "O **Elastic Net** mistura Ridge e Lasso, com um botão `l1_ratio` entre 0 (só Ridge) e 1 (só Lasso).",
         tipo="formula",
         destaque="Ridge encolhe. Lasso encolhe e também zera. Elastic Net faz os dois."),
    Card("Curvas com regressão linear",
         "“Linear” se refere aos **coeficientes**, não ao desenho. Se você cria colunas novas como $x^2$ e $x^3$ (o `PolynomialFeatures`, que vimos na parada 4), "
         "a mesma regressão linear passa a desenhar curvas.\n\n"
         "O preço é o risco de overfitting, e a regularização ajuda a controlá-lo. Receita comum: criar polinômio, padronizar, usar um modelo regularizado.",
         tipo="dica"),
    Card("R²: uma nota de 0 a 1",
         "No laboratório você verá o **R²**. Ele diz **quanto da variação dos dados o modelo consegue explicar**.\n\n"
         "- R² = 1: o modelo acerta tudo.\n"
         "- R² perto de 0: o modelo é tão bom quanto sempre chutar a média.\n"
         "- R² negativo: pior que chutar a média.\n\n"
         "Compare sempre o R² do **treino** com o do **teste**. Uma distância grande é sinal de overfitting.",
         tipo="dica"),
    Card("Escolhendo o α",
         "O melhor $\\alpha$ não se adivinha. Testa-se uma lista de valores e compara-se o resultado em dados que ficaram de fora, com a **validação cruzada** (que veremos na parada 8). "
         "O scikit-learn tem atalhos como `RidgeCV` e `LassoCV`.\n\n"
         "Lembre de padronizar **dentro** do pipeline, para não vazar informação do teste.", tipo="cuidado"),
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
        nome = a.selectbox("Modelo", ["Regressão comum", "Ridge", "Lasso", "Elastic Net"], index=2, key="t105m", help="Regressão comum não tem penalidade. Os outros três têm.")
        la = b.slider("log₁₀(α)", -3.0, 1.5, -0.5, 0.1, key="t105a", help="Força da penalidade em potências de 10: -2 é 0,01; 0 é 1; 1 é 10.")
        l1r = c.slider("l1_ratio (Elastic Net)", 0.0, 1.0, 0.5, 0.1, key="t105l", disabled=nome != "Elastic Net", help="0 = só Ridge, 1 = só Lasso. Só vale para o Elastic Net.")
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
        grau = c1.slider("Grau do polinômio", 1, 15, 12, key="t105g", help="Quanto maior, mais ondulada a curva (parada 4).")
        reg = c2.selectbox("Regularização", ["Nenhuma", "Ridge", "Lasso"], index=1, key="t105rg")
        la2 = c3.slider("log₁₀(α)", -5.0, 1.0, -2.0, 0.25, key="t105a2", disabled=reg == "Nenhuma", help="Força da penalidade em potências de 10.")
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
        st.caption("O formato da nuvem não muda, só a régua. Na escala original, a renda (milhares) parece “mais importante” que a idade só por causa do tamanho dos números.")


LESSON = Lesson(
    id="regularizacao-escala", trilha="t1", num=5, parte="Parte 2 · Regressão",
    titulo="Regularização e escala das variáveis",
    ideia="Domar modelos que tendem ao exagero: encolher coeficientes e colocar as variáveis na mesma régua.",
    duracao="16 min", cards=CARDS, lab=lab, lab_titulo="Laboratório",
    lab_objetivo='Três abas. Na primeira, você usa dados reais de diabetes (10 colunas sobre cada paciente, para prever o quanto a doença avançou).\n\n- **Aba 1:** escolha o modelo (*Regressão comum*, *Ridge*, *Lasso* ou *Elastic Net*) e o α. O controle *log₁₀(α)* usa uma escala em potências de 10: −2 é α = 0,01; 0 é α = 1; 1 é α = 10.\n- **Aba 2:** um polinômio de grau alto tenta seguir os pontos. Você liga e ajusta a regularização.\n- **Aba 3:** compara as escalas das colunas com e sem os escaladores.',
    lab_observe='- **Aba 1:** aumente o α. As barras (coeficientes) encolhem. No Lasso, algumas chegam a **zero** (o número de coeficientes zerados aparece embaixo). Veja o R² do treino e do teste.\n- **Aba 2:** com grau 12 e **sem** regularização, a curva fica doida (overfitting). Ligue o Ridge e aumente o α: ela se acalma.\n- **Aba 3:** a forma da nuvem é a mesma nos três gráficos. O que muda são os números dos eixos.',
    quiz=[
        Q("Qual regularização pode levar coeficientes a zero e assim selecionar variáveis?",
          ["Ridge (L2)", "Lasso (L1)", "Nenhuma", "StandardScaler"], 1, "A penalidade L1 do Lasso leva alguns coeficientes a exatamente zero."),
        Q("O que acontece com os coeficientes quando o α aumenta?",
          ["Crescem", "São contidos (encolhem)", "Não mudam", "Viram categorias"], 1, "Mais α significa penalidade mais forte e coeficientes menores."),
        Q("Por que padronizar as colunas antes de comparar os coeficientes de um modelo linear?",
          ["Para que fiquem na mesma régua e possam ser comparados", "Para remover o ruído", "Para aumentar o número de colunas", "Para que o modelo decore melhor"], 0,
          "Se uma coluna tem números enormes só pela unidade, o seu coeficiente fica pequeno e engana. Na mesma régua, a comparação é justa."),
        Q("Por que o padronizador deve ser ajustado dentro do pipeline, só com o treino?",
          ["Para o código ficar menor", "Para evitar vazamento de informação do teste", "Porque é obrigatório pelo sklearn", "Para acelerar o treino"], 1,
          "Assim, em cada rodada, ele aprende média e desvio só com o treino daquela rodada."),
        Q("Qual é a diferença entre Ridge e Lasso?",
          ["O Ridge encolhe os coeficientes; o Lasso também consegue zerá-los", "O Ridge só funciona com categorias", "O Lasso aumenta os coeficientes", "Não há diferença"], 0,
          "Ridge usa a soma dos quadrados e só encolhe. Lasso usa a soma dos valores absolutos e consegue zerar."),
    ],
    codigo='''
from sklearn.datasets import load_diabetes
from sklearn.linear_model import RidgeCV, LassoCV
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Dados reais de diabetes: X = 10 colunas, y = quanto a doença avançou
X, y = load_diabetes(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=0)

# Cada pipeline padroniza as colunas e depois treina o modelo regularizado.
# O CV no nome (RidgeCV, LassoCV) escolhe o melhor α sozinho, testando vários valores
ridge = make_pipeline(StandardScaler(), RidgeCV(alphas=[0.01, 0.1, 1, 10, 100])).fit(X_tr, y_tr)
lasso = make_pipeline(StandardScaler(), LassoCV(cv=5, random_state=0)).fit(X_tr, y_tr)

# score = R², a nota de 0 a 1 que vimos nos cartões
print("R² Ridge:", ridge.score(X_te, y_te), " R² Lasso:", lasso.score(X_te, y_te))
print("coef. Lasso:", lasso[-1].coef_.round(1))   # coeficientes iguais a zero = colunas descartadas
''',
)
