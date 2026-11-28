import numpy as np
import streamlit as st
from sklearn.linear_model import LinearRegression

from core import ml
from core.lesson import Card, Lesson, Q

CARDS = [
    Card("A reta que melhor explica os dados",
         "A **regressão linear** prevê um número com uma reta. Com uma variável:\n\n"
         "$$\\hat y = \\beta_0 + \\beta_1 x$$\n\n"
         "- $\\beta_0$ é o **intercepto** (valor previsto quando $x=0$).\n"
         "- $\\beta_1$ é a **inclinação**: quanto $\\hat y$ muda quando $x$ sobe uma unidade.\n\n"
         "Aprender é achar os $\\beta$ que deixam a reta mais perto dos pontos.", tipo="formula"),
    Card("Resíduos e erro quadrático",
         "A distância vertical entre cada ponto e a reta é o **resíduo**: $e_i = y_i - \\hat y_i$.\n\n"
         "Para medir o erro total, eleva-se cada resíduo ao quadrado (para não se cancelarem e para punir erros grandes) e tira-se a média — o **MSE**:\n\n"
         "$$MSE = \\frac{1}{n}\\sum_i (y_i-\\hat y_i)^2$$\n\n"
         "Essa é a **função de custo (ou de perda)**: o número que o aprendizado quer minimizar.", tipo="formula"),
    Card("Como a reta é encontrada",
         "Há dois caminhos:\n\n"
         "- **Mínimos quadrados (fórmula fechada)**: uma conta direta que dá o ótimo de uma vez.\n"
         "- **Gradiente descendente**: começa num chute e dá passos pequenos na direção que mais reduz o erro. "
         "O tamanho do passo é a **taxa de aprendizado**.\n\n"
         "A segunda ideia é a que sustenta quase todo o aprendizado de máquina, inclusive as redes neurais.",
         destaque="Taxa de aprendizado muito alta → o erro oscila ou explode. Muito baixa → demora demais."),
    Card("Regressão linear múltipla",
         "Com várias variáveis, cada uma ganha seu coeficiente:\n\n"
         "$$\\hat y=\\beta_0+\\beta_1x_1+\\beta_2x_2+\\dots+\\beta_px_p$$\n\n"
         "Cada $\\beta_j$ diz o efeito de $x_j$ **mantendo as outras fixas**. Variáveis em escalas muito diferentes "
         "deixam os coeficientes difíceis de comparar — daí a importância de padronizar (parada 5)."),
    Card("Olhe os resíduos",
         "Depois de ajustar, plote os resíduos contra as previsões. Se estão espalhados **aleatoriamente em torno de zero**, a reta é adequada. "
         "Se desenham uma **curva**, a relação não é linear; se o espalhamento **aumenta** com a previsão, o erro não é constante.\n\n"
         "Resíduos com padrão são um recado do dado: falta alguma coisa no modelo.", tipo="dica"),
    Card("Cuidados clássicos",
         "- **Outliers** puxam a reta, porque o erro ao quadrado dá muito peso a eles.\n"
         "- **Extrapolar** (prever longe do que viu) é arriscado: a relação pode não continuar linear.\n"
         "- **Correlação não é causa**: o coeficiente descreve associação nos dados, não prova que mexer em $x$ muda $y$.",
         tipo="cuidado"),
]


@st.cache_data(show_spinner=False)
def _dados(ruido, n, outliers):
    r = np.random.default_rng(5)
    x = r.uniform(0, 10, n)
    y = 3 + 2 * x + r.normal(0, ruido, n)
    if outliers:
        x = np.r_[x, [9.2, 9.6, 9.9]]; y = np.r_[y, [-8, -10, -6]]
    return x, y


def _gd(x, y, lr, passos):
    b0 = b1 = 0.0; hist = []
    xs = (x - x.mean()) / x.std()
    w0 = w1 = 0.0
    for _ in range(passos):
        pred = w0 + w1 * xs
        g0 = 2 * np.mean(pred - y); g1 = 2 * np.mean((pred - y) * xs)
        w0 -= lr * g0; w1 -= lr * g1
        mse = np.mean((w0 + w1 * xs - y) ** 2)
        hist.append(mse if np.isfinite(mse) and mse < 1e12 else 1e12)
    b1 = w1 / x.std(); b0 = w0 - b1 * x.mean()
    return b0, b1, np.array(hist)


def lab():
    c1, c2, c3 = st.columns(3)
    ruido = c1.slider("Ruído dos dados", 0.5, 6.0, 2.0, 0.5, key="t103r")
    n = c2.slider("Pontos", 20, 200, 60, 10, key="t103n")
    out = c3.checkbox("Adicionar 3 outliers", key="t103o")
    x, y = _dados(ruido, n, out)
    ols = LinearRegression().fit(x[:, None], y)

    t1, t2, t3 = st.tabs(["🎚️ Ajuste a reta você mesmo", "⛰️ Gradiente descendente", "🔍 Resíduos"])
    with t1:
        a, b = st.columns(2)
        b1 = a.slider("Inclinação (β1)", -2.0, 5.0, 0.5, 0.05, key="t103b1")
        b0 = b.slider("Intercepto (β0)", -10.0, 15.0, 0.0, 0.5, key="t103b0")
        pred = b0 + b1 * x
        mse = np.mean((y - pred) ** 2); mse_ols = np.mean((y - ols.predict(x[:, None])) ** 2)
        mostrar = st.checkbox("Mostrar a melhor reta (mínimos quadrados)", key="t103m")
        f, ax = ml.fig(7, 4)
        ax.scatter(x, y, s=24, color=ml.VERDE, edgecolor="white", zorder=3)
        xs = np.linspace(0, 10, 50)
        ax.plot(xs, b0 + b1 * xs, color=ml.AMBAR, lw=2.6, label="sua reta", zorder=4)
        ax.vlines(x, y, pred, color=ml.ROSA, alpha=.35, lw=1)
        if mostrar:
            ax.plot(xs, ols.predict(xs[:, None]), color=ml.AZUL, lw=2, ls="--", label="melhor reta")
        ax.legend(); ax.set_xlabel("x"); ax.set_ylabel("y")
        ml.mostrar(f)
        m1, m2 = st.columns(2)
        m1.metric("MSE da sua reta", f"{mse:.2f}")
        m2.metric("MSE mínimo possível", f"{mse_ols:.2f}", delta=f"β1={ols.coef_[0]:.2f}  β0={ols.intercept_:.2f}", delta_color="off")
        st.caption("As linhas rosa são os resíduos. Tente reduzir o MSE mexendo nos dois botões.")
    with t2:
        a, b = st.columns(2)
        lr = a.select_slider("Taxa de aprendizado", [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 0.8, 1.05], value=0.1, key="t103lr")
        passos = b.slider("Passos", 5, 200, 40, 5, key="t103p")
        g0, g1, hist = _gd(x, y, lr, passos)
        f, (ax1, ax2) = ml.plt.subplots(1, 2, figsize=(10, 3.8))
        ax1.scatter(x, y, s=18, color=ml.VERDE, edgecolor="white")
        xs = np.linspace(0, 10, 50)
        ax1.plot(xs, g0 + g1 * xs, color=ml.AMBAR, lw=2.4, label="após os passos")
        ax1.plot(xs, ols.predict(xs[:, None]), color=ml.AZUL, ls="--", lw=1.6, label="ótimo")
        ax1.set_ylim(y.min() - 3, y.max() + 3); ax1.legend(); ax1.set_title("Reta encontrada")
        ax2.plot(hist, color=ml.ROSA, lw=2); ax2.set_yscale("log"); ax2.set_xlabel("passo"); ax2.set_ylabel("MSE")
        ax2.set_title("Erro a cada passo")
        ml.mostrar(f)
        if hist[-1] > hist[0]:
            st.error("A taxa de aprendizado está alta demais: o erro **cresce** em vez de cair.")
        elif hist[-1] > mse_ols_ref(ols, x, y) * 1.2:
            st.info("Ainda não convergiu: aumente os passos ou a taxa.")
        else:
            st.success("Convergiu: a reta já está quase igual à de mínimos quadrados.")
    with t3:
        res = y - ols.predict(x[:, None])
        f, (ax1, ax2) = ml.plt.subplots(1, 2, figsize=(10, 3.6))
        ax1.scatter(ols.predict(x[:, None]), res, s=20, color=ml.VERDE, edgecolor="white")
        ax1.axhline(0, color=ml.AMBAR); ax1.set_xlabel("previsão"); ax1.set_ylabel("resíduo"); ax1.set_title("Resíduos × previsão")
        ax2.hist(res, bins=16, color=ml.AZUL, alpha=.8, edgecolor="white"); ax2.set_title("Distribuição dos resíduos")
        ml.mostrar(f)
        st.caption("Sem outliers: nuvem sem padrão e histograma em sino. Ligue os outliers e veja a reta e os resíduos se deformarem.")


def mse_ols_ref(ols, x, y):
    return float(np.mean((y - ols.predict(x[:, None])) ** 2))


LESSON = Lesson(
    id="regressao-linear", trilha="t1", num=3, parte="Parte 2 · Regressão",
    titulo="Regressão linear",
    ideia="Prever um número com uma reta — e entender o que significa “melhor reta”.",
    duracao="15 min", cards=CARDS, lab=lab, lab_titulo="Laboratório",
    quiz=[
        Q("O que o MSE mede?",
          ["A média dos resíduos", "A média dos resíduos ao quadrado", "A correlação entre x e y", "O número de outliers"], 1,
          "MSE = média de (y − ŷ)². Elevar ao quadrado evita cancelamento e pune erros grandes."),
        Q("Qual o efeito de uma taxa de aprendizado excessivamente alta no gradiente descendente?",
          ["Convergência mais precisa", "O erro pode oscilar ou até divergir", "Nenhum efeito", "Menos passos sempre"], 1,
          "Passos grandes demais ultrapassam o mínimo e o erro pode crescer."),
        Q("Na regressão múltipla, β₂ representa…",
          ["O efeito de x₂ em y mantendo as demais variáveis fixas", "A correlação de x₂ com x₁",
           "O erro do modelo", "A média de x₂"], 0, "É o efeito marginal de x₂, com as outras variáveis constantes."),
        Q("Resíduos desenhando uma curva sugerem que…",
          ["O modelo está perfeito", "A relação provavelmente não é linear", "Há poucos dados", "O alvo é categórico"], 1,
          "Um padrão nos resíduos indica estrutura que o modelo linear não capturou."),
    ],
    codigo='''
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

rng = np.random.default_rng(5)
x = rng.uniform(0, 10, 60)
y = 3 + 2 * x + rng.normal(0, 2, 60)

modelo = LinearRegression().fit(x[:, None], y)
print("β0 =", modelo.intercept_, " β1 =", modelo.coef_[0])

residuos = y - modelo.predict(x[:, None])
print("MSE:", mean_squared_error(y, modelo.predict(x[:, None])))

# gradiente descendente "na mão" (x padronizado)
xs = (x - x.mean()) / x.std()
w0 = w1 = 0.0
for _ in range(200):
    pred = w0 + w1 * xs
    w0 -= 0.1 * 2 * np.mean(pred - y)
    w1 -= 0.1 * 2 * np.mean((pred - y) * xs)
''',
)
