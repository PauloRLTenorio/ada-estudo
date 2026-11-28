import numpy as np
import streamlit as st

from core import ml
from core.lesson import Card, Lesson, Q

CARDS = [
    Card("O neurônio artificial",
         "Um neurônio recebe números, faz uma **soma ponderada** e decide quanto “acender”:\n\n"
         "$$z=w_1x_1+w_2x_2+\\dots+b \\qquad a=f(z)$$\n\n"
         "Os **pesos** $w$ dizem a importância de cada entrada; o **viés** $b$ desloca o limiar; $f$ é a **função de ativação**. "
         "Sem $f$ não-linear, empilhar neurônios seria só mais uma regressão linear.", tipo="formula"),
    Card("Funções de ativação",
         "- **Sigmoide**: comprime para (0, 1); boa na saída binária, mas satura (gradiente some).\n"
         "- **Tanh**: comprime para (−1, 1); centrada em zero.\n"
         "- **ReLU** $=\\max(0,z)$: simples, rápida e a padrão nas camadas ocultas.\n"
         "- **Softmax**: na saída com várias classes, vira probabilidades que somam 1.", tipo="ideia"),
    Card("Perceptron e o problema do XOR",
         "O **perceptron** é um neurônio único: desenha uma **reta** e separa classes **linearmente separáveis** (como AND e OR). "
         "Mas o **XOR** — verdadeiro quando exatamente uma das entradas é 1 — não tem solução com uma reta. "
         "Esse limite quase matou o campo nos anos 70; a saída foi **empilhar camadas**.",
         destaque="Uma camada oculta com não-linearidade resolve o XOR."),
    Card("Perceptron multicamadas (MLP)",
         "Um **MLP** organiza neurônios em camadas: **entrada → ocultas → saída**, cada neurônio ligado a todos da camada seguinte (rede *densa*). "
         "As camadas ocultas aprendem **representações** intermediárias dos dados. Com neurônios suficientes, um MLP pode aproximar praticamente qualquer função — "
         "o que não garante que ele a **aprenda** bem dos seus dados."),
    Card("Como a rede aprende",
         "1. **Propagação direta (forward)**: calcula a previsão.\n2. **Função de perda**: mede o erro (entropia cruzada na classificação, MSE na regressão).\n"
         "3. **Retropropagação (backpropagation)**: usa a **regra da cadeia** para calcular o gradiente da perda em relação a **cada** peso, da saída para a entrada.\n"
         "4. **Gradiente descendente**: ajusta cada peso um passo contra o gradiente, com a **taxa de aprendizado**.\n\n"
         "Repete-se em **mini-lotes** (*batches*); uma passada por todos os dados é uma **época**.", tipo="formula"),
    Card("Hiperparâmetros de uma rede",
         "Nº de camadas e de neurônios por camada, função de ativação, **otimizador** (SGD, Adam), **taxa de aprendizado**, tamanho do lote, nº de épocas e regularização. "
         "Regra de bolso: comece **pequeno**, aumente a capacidade até ela sobreajustar e então regularize (próxima parada).", tipo="dica"),
    Card("E o tal do Deep Learning?",
         "É usar redes com **muitas camadas ocultas**, que aprendem representações hierárquicas (bordas → formas → objetos). "
         "Brilha em **dados não estruturados** (imagem, áudio, texto) com **muitos dados** e poder computacional. "
         "Em dados tabulares pequenos, modelos como Random Forest ou Gradient Boosting costumam ganhar e dar menos trabalho.", tipo="cuidado"),
]


@st.cache_data(show_spinner=False)
def _treinar(ds, h, ativ, lr, epocas, seed):
    X, y = ml.dados2d(ds, 300, .3)
    Xs = (X - X.mean(0)) / X.std(0)
    net = ml.RedeNumpy(2, h, ativ, lr=lr, seed=seed).treinar(Xs, y, epocas)
    gx, gy = ml.malha(Xs, .05)
    P = net.prever_proba(np.c_[gx.ravel(), gy.ravel()])[0].reshape(gx.shape)
    acc = float((net.predict(Xs) == y).mean())
    return Xs, y, gx, gy, P, net.hist_treino, acc


def lab():
    t1, t2, t3 = st.tabs(["🔌 Um neurônio e portas lógicas", "🧠 Treine um MLP ao vivo", "🔁 XOR: com e sem camada oculta"])
    with t1:
        a, b, c, d = st.columns(4)
        w1 = a.slider("w1", -5.0, 5.0, 2.0, .1, key="t207w1"); w2 = b.slider("w2", -5.0, 5.0, 2.0, .1, key="t207w2")
        bi = c.slider("viés b", -6.0, 6.0, -3.0, .1, key="t207b"); f = d.selectbox("Ativação", ["degrau", "sigmoide", "tanh", "ReLU"], key="t207f")
        g = np.linspace(-.5, 1.5, 120); X1, X2 = np.meshgrid(g, g); Z = w1 * X1 + w2 * X2 + bi
        A = {"degrau": (Z > 0) * 1.0, "sigmoide": 1 / (1 + np.exp(-Z)), "tanh": np.tanh(Z), "ReLU": np.maximum(0, Z)}[f]
        fig, ax = ml.fig(5.6, 4.2)
        cs = ax.contourf(X1, X2, A, levels=12, cmap="BrBG", alpha=.8); fig.colorbar(cs, ax=ax, label="saída a")
        for (x1, x2), n_ in zip([(0, 0), (0, 1), (1, 0), (1, 1)], ["00", "01", "10", "11"]):
            ax.scatter([x1], [x2], s=140, color="white", edgecolor="#1d2b2a", zorder=5); ax.text(x1 + .04, x2 + .04, n_, fontsize=9)
        ax.set_xlabel("x1"); ax.set_ylabel("x2"); ax.grid(False)
        ml.mostrar(fig)
        st.markdown("**Saída para as 4 entradas:**")
        linhas = {"degrau": lambda z: float(z > 0), "sigmoide": lambda z: 1 / (1 + np.exp(-z)), "tanh": np.tanh, "ReLU": lambda z: max(0.0, z)}[f]
        cols = st.columns(4)
        for col, (x1, x2) in zip(cols, [(0, 0), (0, 1), (1, 0), (1, 1)]):
            col.metric(f"entrada {x1},{x2}", f"{linhas(w1 * x1 + w2 * x2 + bi):.2f}")
        st.caption("Experimente: **w1=w2=2, b=−3** com degrau implementa **AND**; **w1=w2=2, b=−1** implementa **OR**. Tente achar pesos para **XOR** — não existe!")
    with t2:
        a, b, c, d, e = st.columns(5)
        ds = a.selectbox("Dados", ["Luas", "Círculos", "XOR", "Blocos"], key="t207d")
        h = b.slider("Neurônios ocultos", 1, 32, 8, key="t207h")
        ativ = c.selectbox("Ativação", ["tanh", "relu", "sigmoid"], key="t207a")
        lr = d.select_slider("Taxa de aprendizado", [0.005, 0.01, 0.03, 0.1, 0.3, 1.0], value=0.1, key="t207lr")
        ep = e.slider("Épocas", 1, 400, 100, key="t207ep")
        Xs, y, gx, gy, P, hist, acc = _treinar(ds, h, ativ, lr, ep, 1)
        fig, (ax1, ax2) = ml.plt.subplots(1, 2, figsize=(10.5, 4))
        ax1.contourf(gx, gy, P, levels=np.linspace(0, 1, 11), cmap="BrBG_r", alpha=.55); ax1.contour(gx, gy, P, levels=[.5], colors="#1d2b2a", linewidths=2.2)
        for k in (0, 1): ax1.scatter(Xs[y == k, 0], Xs[y == k, 1], s=20, color=ml.CLASSES[k], edgecolor="white")
        ax1.set_title(f"Fronteira após {ep} épocas — acurácia {acc:.0%}"); ax1.grid(False)
        ax2.plot(range(1, len(hist) + 1), hist, color=ml.ROSA, lw=2.4); ax2.set_xlabel("época"); ax2.set_ylabel("perda (entropia cruzada)"); ax2.set_title("Curva de aprendizado")
        ml.mostrar(fig)
        n_par = 2 * h + h + h + 1
        st.caption(f"Esta rede tem **{n_par} parâmetros** ({h} neurônios ocultos). Com 1–2 neurônios ela subajusta **XOR e Círculos** (Luas ainda passa razoavelmente); com taxa baixa, precisa de mais épocas. "
                   "Com taxa alta demais, a perda oscila. Aumente as épocas e veja a fronteira se curvar.")
    with t3:
        modo = st.radio("Arquitetura", ["Sem camada oculta (1 neurônio)", "Com camada oculta (4 neurônios)"], horizontal=True, key="t207x")
        h = 1 if modo.startswith("Sem") else 4
        Xs, y, gx, gy, P, hist, acc = _treinar("XOR", h, "tanh", .1, 300, 3)
        fig, ax = ml.fig(5.8, 4.2)
        ax.contourf(gx, gy, P, levels=np.linspace(0, 1, 11), cmap="BrBG_r", alpha=.55); ax.contour(gx, gy, P, levels=[.5], colors="#1d2b2a", linewidths=2.2)
        for k in (0, 1): ax.scatter(Xs[y == k, 0], Xs[y == k, 1], s=20, color=ml.CLASSES[k], edgecolor="white")
        ax.set_title(f"XOR — acurácia {acc:.0%}"); ax.grid(False)
        ml.mostrar(fig)
        st.caption("Um único neurônio (com a saída sigmoide) traça **uma** fronteira suave e não separa o XOR (~50–75%). Com 4 neurônios ocultos a rede compõe regiões e acerta cerca de 90%.")


LESSON = Lesson(
    id="redes-neurais", trilha="t2", num=7, parte="Parte 3 · Redes neurais",
    titulo="Redes neurais artificiais: do neurônio ao MLP",
    ideia="Neurônios simples empilhados em camadas, ajustados por retropropagação, aprendem funções complexas.",
    duracao="22 min", cards=CARDS, lab=lab, lab_titulo="Laboratório",
    quiz=[
        Q("O que a função de ativação não linear permite?", ["Menos parâmetros", "Que várias camadas aprendam relações não lineares", "Dispensar dados", "Treinar sem erro"], 1,
          "Sem ela, a rede inteira equivaleria a uma única transformação linear."),
        Q("Um perceptron de um único neurônio…", ["Resolve XOR", "Só separa classes linearmente separáveis", "Precisa de convolução", "Não aprende"], 1, "A fronteira é uma reta/plano."),
        Q("Backpropagation serve para…", ["Embaralhar os dados", "Calcular o gradiente da perda em relação a cada peso usando a regra da cadeia", "Escolher o número de camadas", "Normalizar entradas"], 1,
          "Ele propaga o erro da saída para as camadas anteriores."),
        Q("Uma época é…", ["Uma atualização de peso", "Uma passada completa por todos os dados de treino", "Um mini-lote", "Uma camada"], 1, "Várias atualizações de mini-lote compõem uma época."),
        Q("A função de saída típica para classificação em várias classes é…", ["ReLU", "Softmax", "Degrau", "Linear"], 1, "Softmax converte em probabilidades que somam 1."),
    ],
    codigo='''
# Com scikit-learn (rápido para tabulares)
from sklearn.datasets import make_moons
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split

X, y = make_moons(600, noise=0.3, random_state=0)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, stratify=y, random_state=0)
rede = make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(16, 8), activation="relu", max_iter=500, random_state=0))
rede.fit(X_tr, y_tr); print("teste:", rede.score(X_te, y_te))

# Com Keras / TensorFlow (o que se usa em Deep Learning)
# import tensorflow as tf
# modelo = tf.keras.Sequential([
#     tf.keras.layers.Input((2,)),
#     tf.keras.layers.Dense(16, activation="relu"),
#     tf.keras.layers.Dense(8, activation="relu"),
#     tf.keras.layers.Dense(1, activation="sigmoid"),
# ])
# modelo.compile(optimizer=tf.keras.optimizers.Adam(0.01), loss="binary_crossentropy", metrics=["accuracy"])
# modelo.fit(X_tr, y_tr, epochs=100, batch_size=32, validation_split=0.2)
''',
)
