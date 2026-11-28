import numpy as np
import streamlit as st
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from core import ml
from core.lesson import Card, Lesson, Q

CARDS = [
    Card("O objetivo é generalizar",
         "Um modelo que acerta os dados de treino mas falha em dados novos **não aprendeu — decorou**. "
         "A palavra-chave do aprendizado de máquina é **generalização**: funcionar bem para casos que o modelo nunca viu."),
    Card("Ruído: o que nenhum modelo explica",
         "Todo dado real vem com **ruído**: variações que não dependem das variáveis que você mediu (erro de medida, fatores ocultos, acaso). "
         "Existe um piso de erro que nem o melhor modelo do mundo ultrapassa.\n\n"
         "Por isso, zerar o erro de treino não é uma meta — normalmente é sinal de que o modelo está **copiando o ruído**."),
    Card("Underfitting e overfitting",
         "- **Underfitting (subajuste)**: o modelo é simples demais e não captura o padrão. Erra no treino **e** no teste.\n"
         "- **Overfitting (sobreajuste)**: o modelo é complexo demais e se agarra ao ruído. Erra pouco no treino e **muito no teste**.\n\n"
         "A zona boa fica no meio: complexidade suficiente para o padrão, não para o ruído.",
         destaque="Treino ótimo + teste ruim = overfitting. Os dois ruins = underfitting."),
    Card("Viés e variância",
         "O erro esperado de um modelo se decompõe (em termos simples) assim:\n\n"
         "$$\\text{erro} = \\text{viés}^2 + \\text{variância} + \\text{ruído}$$\n\n"
         "- **Viés**: o quanto o modelo, em média, erra por ser rígido demais (suposições fortes).\n"
         "- **Variância**: o quanto as previsões mudam se você treinar com outra amostra dos dados.\n\n"
         "Modelos simples → viés alto, variância baixa. Modelos complexos → viés baixo, variância alta. É o famoso **trade-off**.",
         tipo="formula"),
    Card("Como diagnosticar",
         "Compare o erro no **treino** com o erro no **teste** (ou na validação):\n\n"
         "- Os dois altos e parecidos → subajuste (falta complexidade, ou faltam variáveis boas).\n"
         "- Treino baixo e teste alto, com grande diferença → sobreajuste (sobra complexidade, faltam dados, ou falta regularização).\n\n"
         "A **curva de erro × complexidade** tem um formato de “U” no teste: o fundo do U é o ponto ideal.", tipo="dica"),
    Card("Mais variáveis, mais risco",
         "Adicionar variáveis aumenta a flexibilidade do modelo. Com poucos exemplos e muitas variáveis, ele encontra padrões que não existem. "
         "Remédios: mais dados, menos variáveis, modelos mais simples ou **regularização** (próxima parada).",
         tipo="cuidado"),
]


def _gerar(ruido, n, seed=11):
    r = np.random.default_rng(seed)
    x = np.sort(r.uniform(0, 1, n))
    y = np.sin(2 * np.pi * x) + r.normal(0, ruido, n)
    return x[:, None], y


def _modelo(grau):
    return make_pipeline(PolynomialFeatures(grau, include_bias=False), StandardScaler(), LinearRegression())


def lab():
    st.markdown("Os dados vêm de uma curva senoidal com ruído. O modelo é um **polinômio**: quanto maior o grau, mais flexível.")
    c1, c2, c3 = st.columns(3)
    grau = c1.slider("Grau do polinômio", 1, 15, 3, key="t104g")
    ruido = c2.slider("Ruído", 0.05, 0.6, 0.25, 0.05, key="t104r")
    n = c3.slider("Pontos de treino", 15, 120, 30, 5, key="t104n")

    X, y = _gerar(ruido, n)
    Xt, yt = _gerar(ruido, 400, seed=99)  # teste grande e independente
    m = _modelo(grau).fit(X, y)
    e_tr = mean_squared_error(y, m.predict(X)); e_te = mean_squared_error(yt, m.predict(Xt))

    xs = np.linspace(0, 1, 300)[:, None]
    f, (ax1, ax2) = ml.plt.subplots(1, 2, figsize=(10.5, 4))
    ax1.scatter(X[:, 0], y, s=26, color=ml.VERDE, edgecolor="white", zorder=3, label="treino")
    ax1.plot(xs[:, 0], np.sin(2 * np.pi * xs[:, 0]), color=ml.CINZA, ls="--", lw=1.4, label="verdade")
    ax1.plot(xs[:, 0], m.predict(xs), color=ml.AMBAR, lw=2.6, label=f"grau {grau}")
    ax1.set_ylim(-2.2, 2.2); ax1.legend(loc="upper right"); ax1.set_title("O ajuste")

    graus = range(1, 16)
    tr, te = [], []
    for g in graus:
        mm = _modelo(g).fit(X, y)
        tr.append(mean_squared_error(y, mm.predict(X))); te.append(mean_squared_error(yt, mm.predict(Xt)))
    ax2.plot(graus, tr, color=ml.VERDE, lw=2, marker="o", ms=4, label="erro de treino")
    ax2.plot(graus, te, color=ml.ROSA, lw=2, marker="o", ms=4, label="erro de teste")
    ax2.axvline(grau, color=ml.AMBAR, lw=2, alpha=.6)
    ax2.set_yscale("log"); ax2.set_xlabel("grau (complexidade)"); ax2.set_ylabel("MSE (escala log)")
    ax2.legend(); ax2.set_title("Erro × complexidade")
    ml.mostrar(f)

    a, b, c = st.columns(3)
    a.metric("Erro no treino", f"{e_tr:.3f}")
    b.metric("Erro no teste", f"{e_te:.3f}")
    melhor = int(np.argmin(te)) + 1
    c.metric("Melhor grau (teste)", melhor)
    if e_te > 3 * e_tr and grau > melhor:
        st.error("**Overfitting**: o erro de treino é bem menor que o de teste. O polinômio está seguindo o ruído.")
    elif grau < melhor and e_tr > .5 * e_te and e_te > ruido ** 2 * 2:
        st.warning("**Underfitting**: o modelo é simples demais para a curva.")
    else:
        st.success("Boa generalização: treino e teste próximos, perto do piso de ruído.")
    st.caption("Experimente aumentar os pontos de treino: com mais dados, graus altos sofrem bem menos.")


LESSON = Lesson(
    id="vies-variancia", trilha="t1", num=4, parte="Parte 2 · Regressão",
    titulo="Viés, variância e overfitting",
    ideia="Por que um modelo mais complexo nem sempre é melhor — e como enxergar isso nos erros.",
    duracao="14 min", cards=CARDS, lab=lab, lab_titulo="Laboratório",
    quiz=[
        Q("Erro de treino muito baixo e erro de teste alto indicam…",
          ["Underfitting", "Overfitting", "Modelo ideal", "Dados sem ruído"], 1,
          "O modelo se ajustou ao treino (inclusive ao ruído) mas não generaliza."),
        Q("Modelos muito simples tendem a ter…",
          ["Viés alto e variância baixa", "Viés baixo e variância alta", "Viés e variância altos", "Nenhum erro"], 0,
          "Rigidez gera viés; pouca flexibilidade deixa as previsões estáveis (variância baixa)."),
        Q("Qual dessas ações combate o overfitting?",
          ["Aumentar o grau do polinômio", "Conseguir mais dados de treino", "Treinar por mais tempo sem controle", "Remover o conjunto de teste"], 1,
          "Mais dados dificultam decorar o ruído. Regularização e modelos mais simples também ajudam."),
        Q("Um erro de treino igual a zero é…",
          ["Sempre a meta", "Frequentemente sinal de que o modelo copiou o ruído", "Impossível", "Prova de que não há ruído"], 1,
          "Dados reais têm ruído; zerar o erro costuma significar memorização."),
    ],
    codigo='''
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

rng = np.random.default_rng(11)
def gerar(n):
    x = rng.uniform(0, 1, n)
    return x[:, None], np.sin(2*np.pi*x) + rng.normal(0, .25, n)

X_tr, y_tr = gerar(30)
X_te, y_te = gerar(400)

for grau in (1, 3, 9, 15):
    m = make_pipeline(PolynomialFeatures(grau, include_bias=False), StandardScaler(), LinearRegression())
    m.fit(X_tr, y_tr)
    print(grau, "treino:", round(mean_squared_error(y_tr, m.predict(X_tr)), 3),
          "teste:", round(mean_squared_error(y_te, m.predict(X_te)), 3))
''',
)
