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
         "Um aluno que decora as respostas da lista de exercícios vai bem na lista e mal na prova. Com modelos é igual: "
         "um modelo que acerta os dados de treino mas falha em dados novos **não aprendeu, decorou**.\n\n"
         "A palavra-chave do aprendizado de máquina é **generalização**: funcionar bem para casos que o modelo nunca viu.",
         destaque="Bom modelo = bom em dados novos."),
    Card("Ruído: o que nenhum modelo explica",
         "Todo dado real vem com **ruído**: variações que não dependem do que você mediu (erro de medida, fatores ocultos, acaso). "
         "Existe um piso de erro que nem o melhor modelo do mundo consegue ultrapassar.\n\n"
         "Por isso, **zerar o erro de treino não é meta**. Normalmente é sinal de que o modelo está **copiando o ruído**."),
    Card("Modelos mais ou menos flexíveis: o polinômio",
         "Para ver a ideia, vamos usar uma curva que dá para deixar mais ou menos flexível: o **polinômio**. "
         "O **grau** dele controla a flexibilidade:\n\n"
         "- grau 1 é uma **reta**;\n"
         "- grau 2 é uma curva com **uma dobra** (como uma parábola);\n"
         "- graus altos fazem curvas com **muitas ondulações**, que conseguem passar perto de quase todos os pontos.\n\n"
         "Quanto maior o grau, mais flexível, ou seja, mais **complexo** é o modelo.",
         destaque="Grau maior = modelo mais flexível = mais complexo."),
    Card("Underfitting e overfitting",
         "- **Underfitting (subajuste):** o modelo é simples demais e não captura o padrão. Erra no treino **e** no teste. Exemplo: uma reta tentando seguir uma onda.\n"
         "- **Overfitting (sobreajuste):** o modelo é complexo demais e se agarra ao ruído. Erra pouco no treino e **muito no teste**.\n\n"
         "A zona boa fica no meio: complexidade suficiente para o padrão, mas não para o ruído.",
         destaque="Treino ótimo e teste ruim = overfitting. Os dois ruins = underfitting."),
    Card("Viés e variância",
         "O erro esperado de um modelo se divide, em termos simples, assim:\n\n"
         "$$\\text{erro} = \\text{viés}^2 + \\text{variância} + \\text{ruído}$$\n\n"
         "- **Viés:** o quanto o modelo erra, em média, por ser rígido demais. Uma reta tentando seguir uma onda tem viés alto.\n"
         "- **Variância:** o quanto as previsões mudariam se você treinasse com outra amostra dos dados. Uma curva muito ondulada muda muito de uma amostra para outra.\n\n"
         "Modelos simples: viés alto e variância baixa. Modelos complexos: viés baixo e variância alta. Esse equilíbrio é o famoso **trade-off**.",
         tipo="formula"),
    Card("Como diagnosticar",
         "Compare o erro no **treino** com o erro no **teste**:\n\n"
         "- Os dois altos e parecidos: **subajuste** (falta complexidade ou faltam variáveis boas).\n"
         "- Treino baixo e teste alto, com grande diferença: **sobreajuste** (sobra complexidade, faltam dados ou falta regularização).\n\n"
         "No gráfico de erro contra complexidade, o erro de teste desenha um **“U”**. O fundo do U é o ponto ideal.", tipo="dica"),
    Card("Mais variáveis, mais risco",
         "Adicionar variáveis (colunas) aumenta a flexibilidade do modelo. Com poucos exemplos e muitas variáveis, ele encontra padrões que não existem. "
         "Remédios: **mais dados**, menos variáveis, modelos mais simples ou **regularização** (próxima parada).",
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
    st.markdown("Os pontos vêm de uma curva em onda com ruído. O modelo é um **polinômio**: quanto maior o grau, mais flexível. O erro usado é o **MSE** da parada 3.")
    c1, c2, c3 = st.columns(3)
    grau = c1.slider("Grau do polinômio", 1, 15, 3, key="t104g", help="1 = reta. Quanto maior, mais ondulada e flexível a curva.")
    ruido = c2.slider("Ruído", 0.05, 0.6, 0.25, 0.05, key="t104r", help="O quanto os pontos se afastam da curva verdadeira.")
    n = c3.slider("Pontos de treino", 15, 120, 30, 5, key="t104n", help="Quantos exemplos o modelo usa para aprender.")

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
    ax2.set_yscale("log"); ax2.set_xlabel("grau (complexidade)"); ax2.set_ylabel("erro MSE (escala log: cada marca vale 10×)")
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
    lab_objetivo='Os pontos verdes vêm de uma curva em onda (a **verdade**, tracejada) com um pouco de ruído. O modelo é um **polinômio**. Seu desafio é achar o grau em que ele generaliza bem.\n\n- **Grau do polinômio:** a flexibilidade do modelo (1 = reta; 15 = curva muito ondulada).\n- **Ruído:** o quanto os pontos fogem da verdade.\n- **Pontos de treino:** quantos exemplos o modelo usa para aprender.',
    lab_observe='- **Gráfico da esquerda:** a linha laranja é o modelo. Com grau 1, ela não acompanha a onda (**underfitting**). Com grau 15 e poucos pontos, ela faz ondas malucas para passar pelos pontos (**overfitting**).\n- **Gráfico da direita:** o erro de treino só cai conforme o grau sobe, mas o erro de teste faz um “U”. O melhor grau é o fundo do U.\n- Aumente os **pontos de treino**: o overfitting diminui. Dados demais atrapalham quem quer decorar.',
    quiz=[
        Q("Erro de treino muito baixo e erro de teste alto indicam…",
          ["Underfitting", "Overfitting", "Modelo ideal", "Dados sem ruído"], 1,
          "O modelo se ajustou ao treino (inclusive ao ruído), mas não generaliza."),
        Q("Modelos muito simples (como uma reta tentando seguir uma onda) tendem a ter…",
          ["Viés alto e variância baixa", "Viés baixo e variância alta", "Viés e variância altos", "Nenhum erro"], 0,
          "A rigidez gera viés. E, como mudam pouco de uma amostra para outra, a variância é baixa."),
        Q("Qual dessas ações combate o overfitting?",
          ["Aumentar o grau do polinômio", "Conseguir mais dados de treino", "Treinar por mais tempo sem controle", "Remover o conjunto de teste"], 1,
          "Com mais dados fica mais difícil decorar o ruído. Modelos mais simples e a regularização também ajudam."),
        Q("Um erro de treino igual a zero é…",
          ["Sempre a meta", "Frequentemente sinal de que o modelo copiou o ruído", "Impossível", "Prova de que não há ruído"], 1,
          "Dados reais têm ruído. Zerar o erro costuma significar memorização."),
    ],
    codigo='''
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

# Gera dados de uma onda (seno) com ruído
rng = np.random.default_rng(11)
def gerar(n):
    x = rng.uniform(0, 1, n)
    return x[:, None], np.sin(2*np.pi*x) + rng.normal(0, .25, n)

X_tr, y_tr = gerar(30)      # poucos pontos para treinar
X_te, y_te = gerar(400)     # muitos pontos NOVOS para testar

# Testa polinômios de graus diferentes e compara o erro no treino e no teste
for grau in (1, 3, 9, 15):
    m = make_pipeline(PolynomialFeatures(grau, include_bias=False), StandardScaler(), LinearRegression())
    m.fit(X_tr, y_tr)
    print(grau, "treino:", round(mean_squared_error(y_tr, m.predict(X_tr)), 3),
          "teste:", round(mean_squared_error(y_te, m.predict(X_te)), 3))
''',
)
