import numpy as np
import streamlit as st
from sklearn.linear_model import LinearRegression

from core import ml
from core.lesson import Card, Lesson, Q

CARDS = [
    Card("Uma reta que passa perto dos pontos",
         "Suponha que você tem pares de números, como **horas de estudo** e **nota na prova**, e quer prever a nota de quem estudou 5 horas. "
         "A **regressão linear** faz isso com uma **reta** que passa o mais perto possível de todos os pontos.\n\n"
         "A reta é descrita por dois números:\n\n"
         "$$\\hat y = \\beta_0 + \\beta_1 x$$\n\n"
         "- $x$ é o que você sabe (horas de estudo) e $\\hat y$ (lê-se “y chapéu”) é a **previsão** (a nota).\n"
         "- $\\beta_0$ é o **intercepto**: o valor previsto quando $x = 0$ (onde a reta cruza o eixo vertical).\n"
         "- $\\beta_1$ é a **inclinação**: quanto a previsão sobe quando $x$ sobe uma unidade.\n\n"
         "Aprender é achar os $\\beta$ que deixam a reta mais perto dos pontos.", tipo="formula",
         destaque="Dois botões definem a reta: a inclinação e o ponto onde ela começa."),
    Card("Resíduo: o erro de cada ponto",
         "Para saber se uma reta é boa, olhe a distância vertical entre cada ponto e a reta. Essa distância é o **resíduo**: o quanto a previsão errou naquele ponto.\n\n"
         "$$e_i = y_i - \\hat y_i$$\n\n"
         "Resíduo positivo: o ponto está acima da reta. Negativo: abaixo. Quanto mais perto de zero, melhor.", tipo="formula"),
    Card("Um número para o erro total: MSE",
         "Somar os resíduos não serve, porque positivos e negativos se cancelam. Então **eleva-se cada resíduo ao quadrado** e tira-se a média. "
         "É o **MSE** (erro quadrático médio):\n\n"
         "$$MSE = \\frac{1}{n}\\sum_i (y_i-\\hat y_i)^2$$\n\n"
         "Elevar ao quadrado também faz erros grandes pesarem muito mais que erros pequenos.\n\n"
         "Esse número é a **função de custo** (ou de perda): é o que o aprendizado tenta **deixar o menor possível**.", tipo="formula",
         destaque="Reta melhor = MSE menor."),
    Card("Como o computador acha a melhor reta",
         "Há dois caminhos:\n\n"
         "- **Mínimos quadrados:** uma fórmula que entrega a reta ótima de uma vez.\n"
         "- **Gradiente descendente:** parte de um chute e vai dando **passos pequenos na direção que reduz o erro**, como descer uma montanha no escuro, sentindo o chão. "
         "O tamanho de cada passo se chama **taxa de aprendizado**.\n\n"
         "A segunda ideia é a base de quase todo o aprendizado de máquina, inclusive das redes neurais.",
         destaque="Taxa muito alta: o erro oscila ou explode. Taxa muito baixa: demora demais."),
    Card("Com várias informações: regressão múltipla",
         "Para prever o preço de um imóvel, você usa área, quartos, idade… Cada informação ganha o seu coeficiente:\n\n"
         "$$\\hat y=\\beta_0+\\beta_1x_1+\\beta_2x_2+\\dots+\\beta_px_p$$\n\n"
         "Cada $\\beta_j$ diz o efeito de $x_j$ **mantendo as outras fixas**. "
         "Se as colunas estão em escalas muito diferentes (metros e reais), os coeficientes ficam difíceis de comparar. Por isso se padroniza (parada 5)."),
    Card("Olhe os resíduos",
         "Depois de ajustar a reta, faça um gráfico dos resíduos contra as previsões. Se eles estão **espalhados ao acaso em torno de zero**, a reta é adequada. "
         "Se desenham uma **curva**, a relação não é uma reta. Se o espalhamento **aumenta** junto com a previsão, o erro não é constante.\n\n"
         "Resíduos com padrão são um recado dos dados: falta algo no modelo.", tipo="dica"),
    Card("Cuidados clássicos",
         "- **Outliers** (pontos muito fora do normal) **puxam a reta**, porque o erro ao quadrado dá muito peso a eles.\n"
         "- **Extrapolar** (prever bem longe do que o modelo viu) é arriscado: a relação pode deixar de ser reta.\n"
         "- **Correlação não é causa:** o coeficiente descreve associação nos dados, não prova que mexer em $x$ muda $y$.",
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
    ruido = c1.slider("Ruído dos dados", 0.5, 6.0, 2.0, 0.5, key="t103r", help="O quanto os pontos se espalham em torno da reta verdadeira.")
    n = c2.slider("Pontos", 20, 200, 60, 10, key="t103n", help="Quantos exemplos existem.")
    out = c3.checkbox("Adicionar 3 outliers", key="t103o", help="Acrescenta 3 pontos muito fora do padrão, para ver o efeito na reta.")
    x, y = _dados(ruido, n, out)
    ols = LinearRegression().fit(x[:, None], y)

    t1, t2, t3 = st.tabs(["🎚️ Ajuste a reta você mesmo", "⛰️ Gradiente descendente", "🔍 Resíduos"])
    with t1:
        a, b = st.columns(2)
        b1 = a.slider("Inclinação (β1)", -2.0, 5.0, 0.5, 0.05, key="t103b1", help="Quanto a reta sobe quando x aumenta 1.")
        b0 = b.slider("Intercepto (β0)", -10.0, 15.0, 0.0, 0.5, key="t103b0", help="Altura em que a reta começa (valor quando x = 0).")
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
        lr = a.select_slider("Taxa de aprendizado", [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 0.8, 1.05], value=0.1, key="t103lr", help="O tamanho de cada passo. Pequena demais demora; grande demais perde o rumo.")
        passos = b.slider("Passos", 5, 200, 40, 5, key="t103p", help="Quantos passos o gradiente descendente dá.")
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
    lab_objetivo='A regressão linear aqui tem 3 abas. Antes delas, três controles mudam os dados: *Ruído dos dados* (o quanto os pontos se espalham em torno da reta verdadeira), *Pontos* (quantos exemplos) e *Adicionar 3 outliers* (acrescenta 3 pontos muito fora do padrão).\n\n- **Aba 1:** você move a inclinação (β1) e o intercepto (β0) para tentar chegar à melhor reta. O objetivo é **baixar o MSE**.\n- **Aba 2:** vê o gradiente descendente descendo o erro. Você escolhe a taxa de aprendizado e o número de passos.\n- **Aba 3:** olha os resíduos da melhor reta.',
    lab_observe='- **Aba 1:** as linhas rosa são os resíduos. Quando você chega perto da melhor reta, elas ficam curtas e o MSE cai até o valor mínimo mostrado.\n- **Aba 2:** com taxa pequena o erro cai devagar. Com taxa muito alta (0,8 ou 1,05) o erro **sobe**. Há um ponto doce no meio.\n- **Aba 3:** sem outliers os resíduos se espalham sem padrão. Ligue os outliers e veja a reta se desviar e os resíduos ficarem tortos.',
    quiz=[
        Q("O que o MSE mede?",
          ["A média dos resíduos", "A média dos resíduos ao quadrado", "A correlação entre x e y", "O número de outliers"], 1,
          "MSE = média de (y − ŷ)². Elevar ao quadrado evita o cancelamento entre erros positivos e negativos e dá peso aos erros grandes."),
        Q("No gradiente descendente, o que acontece se a taxa de aprendizado for alta demais?",
          ["A reta fica mais precisa", "O erro pode oscilar ou até crescer", "Nada muda", "Ele termina em menos passos e sempre acerta"], 1,
          "Passos grandes demais ultrapassam o ponto de menor erro, e o erro pode crescer em vez de cair."),
        Q("Na regressão múltipla, o que o coeficiente β₂ representa?",
          ["O efeito de x₂ em y mantendo as demais variáveis fixas", "A correlação de x₂ com x₁",
           "O erro do modelo", "A média de x₂"], 0, "É o efeito de x₂ sobre a previsão, com as outras variáveis constantes."),
        Q("Os resíduos formam uma curva no gráfico. O que isso sugere?",
          ["O modelo está perfeito", "A relação provavelmente não é uma reta", "Há poucos dados", "O alvo é uma categoria"], 1,
          "Um padrão nos resíduos mostra uma estrutura que a reta não capturou."),
        Q("Por que um outlier atrapalha a regressão linear?",
          ["Porque o erro ao quadrado dá muito peso a ele e puxa a reta", "Porque o outlier tem x igual a zero",
           "Porque a regressão ignora todos os pontos", "Porque o outlier muda o número de colunas"], 0,
          "Um ponto muito distante tem resíduo enorme, e ao quadrado vira um erro gigante. A reta se desloca para tentar reduzi-lo."),
    ],
    codigo='''
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

# Dados de exemplo: y = 3 + 2*x, mais um pouco de ruído
rng = np.random.default_rng(5)
x = rng.uniform(0, 10, 60)
y = 3 + 2 * x + rng.normal(0, 2, 60)

# Ajusta a reta (mínimos quadrados). O x precisa ter formato de tabela: x[:, None]
modelo = LinearRegression().fit(x[:, None], y)
print("β0 (intercepto) =", modelo.intercept_, " β1 (inclinação) =", modelo.coef_[0])

# Resíduos = valor real - previsão. MSE = média dos resíduos ao quadrado
previsao = modelo.predict(x[:, None])
residuos = y - previsao
print("MSE:", mean_squared_error(y, previsao))

# Gradiente descendente "na mão" (com x padronizado): a cada passo, ajusta w0 e w1 um pouco
xs = (x - x.mean()) / x.std()
w0 = w1 = 0.0
taxa = 0.1                                       # taxa de aprendizado: o tamanho do passo
for _ in range(200):
    pred = w0 + w1 * xs
    w0 -= taxa * 2 * np.mean(pred - y)           # desce um pouco na direção que reduz o erro
    w1 -= taxa * 2 * np.mean((pred - y) * xs)
''',
)
