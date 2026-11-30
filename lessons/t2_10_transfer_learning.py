import numpy as np
import streamlit as st
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from core import ml
from core.lesson import Card, Lesson, Q

CARDS = [
    Card("Não comece do zero",
         "Treinar uma rede profunda do zero exige **milhões de imagens**, muitos dias de GPU (um tipo de processador, muito rápido para redes) e dinheiro. "
         "Mas o que uma rede aprendeu em uma tarefa grande (bordas, texturas, formas) serve também para **outras tarefas**.\n\n"
         "**Transfer learning** é reaproveitar uma rede já treinada como ponto de partida para o seu problema.",
         destaque="Reaproveite o que já foi aprendido."),
    Card("Arquiteturas famosas",
         "Redes treinadas no **ImageNet** (milhões de fotos, 1.000 classes) viraram padrões reutilizáveis:\n\n"
         "- **LeNet** (anos 90): a pioneira, para dígitos.\n"
         "- **AlexNet** (2012): começou a era do deep learning em imagens.\n"
         "- **VGG:** blocos simples e profundos, pesada.\n"
         "- **Inception/GoogLeNet:** filtros de vários tamanhos em paralelo.\n"
         "- **ResNet:** conexões que “pulam” camadas e permitem centenas de camadas.\n"
         "- **MobileNet / EfficientNet:** leves e eficientes, ótimas para celular e produção.", tipo="ideia"),
    Card("Estratégia 1: extração de características",
         "Carregue a rede pré-treinada **sem a última camada** (a “cabeça” de classificação), **congele** todo o resto (os pesos não mudam mais) e treine **só uma nova cabeça** "
         "(uma ou duas camadas densas) para as suas classes. A base funciona como um **extrator de características** pronto. É rápido e exige pouco dado.", tipo="dica"),
    Card("Estratégia 2: ajuste fino (fine-tuning)",
         "Depois de treinar a nova cabeça, **descongele** as últimas camadas da base e continue treinando com uma **taxa de aprendizado muito pequena**, "
         "para adaptar características mais específicas ao seu domínio. As camadas iniciais (bordas, cores) são genéricas e quase nunca precisam mudar.",
         destaque="Congelar = pesos fixos. Fine-tuning = pesos livres, mas com passo minúsculo."),
    Card("Qual estratégia usar?",
         "Depende de dois fatores: **quanto dado você tem** e **quão parecido** o seu problema é com o original (o ImageNet).\n\n"
         "- Pouco dado, problema parecido: só a cabeça (extração).\n"
         "- Muito dado, problema parecido: fine-tuning das últimas camadas.\n"
         "- Pouco dado, problema diferente: extração usando camadas intermediárias, com cuidado.\n"
         "- Muito dado, problema diferente: fine-tuning mais profundo (ou treinar do zero).", tipo="formula"),
    Card("Cuidados",
         "- Use o **mesmo pré-processamento** com que a rede foi treinada (tamanho da imagem, normalização).\n"
         "- No fine-tuning, use **taxa de aprendizado baixa** (por exemplo, 0,00001), senão você destrói o que a rede sabia.\n"
         "- Cuidado com as camadas de **BatchNorm** ao congelar.\n"
         "- Confira a **licença** do modelo pré-treinado.", tipo="cuidado"),
]


@st.cache_data(show_spinner=False)
def _experimento(n_por_classe, seeds=10):
    """Origem: reconhecer os 10 dígitos (900 imagens). Destino: tarefa NOVA, par × ímpar, em imagens diferentes e com poucos rótulos."""
    import warnings
    d = load_digits(); X, y = d.data / 16.0, d.target
    perm = np.random.default_rng(0).permutation(len(X)); src, tgt = perm[:900], perm[900:]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pre = MLPClassifier((64,), max_iter=300, random_state=0).fit(X[src], y[src])
        W, b = pre.coefs_[0], pre.intercepts_[0]
        feat = lambda Z: np.maximum(0, Z @ W + b)   # camada oculta CONGELADA (ReLU)
        XT, yT = X[tgt], y[tgt] % 2
        res = {"Pixels + regressão logística": [], "Rede treinada do zero (MLP)": [], "Transfer: base congelada + logística": []}
        for s in range(seeds):
            r = np.random.default_rng(s)
            idx = np.concatenate([r.choice(np.where(yT == c)[0], n_por_classe, replace=False) for c in (0, 1)])
            te = np.setdiff1d(np.arange(len(yT)), idx)
            Xt, yt, Xe, ye = XT[idx], yT[idx], XT[te], yT[te]
            res["Pixels + regressão logística"].append(LogisticRegression(max_iter=3000).fit(Xt, yt).score(Xe, ye))
            res["Rede treinada do zero (MLP)"].append(MLPClassifier((64,), max_iter=400, random_state=s).fit(Xt, yt).score(Xe, ye))
            sc = StandardScaler().fit(feat(Xt))
            res["Transfer: base congelada + logística"].append(LogisticRegression(max_iter=3000).fit(sc.transform(feat(Xt)), yt).score(sc.transform(feat(Xe)), ye))
    return {k: (float(np.mean(v)), float(np.std(v))) for k, v in res.items()}


def lab():
    t1, t2, t3 = st.tabs(["🧪 Experimento real (dígitos)", "🧊 Congelar × descongelar", "🧭 Qual estratégia?"])
    with t1:
        st.markdown("**Tarefa de origem:** reconhecer os **10 dígitos** com ~900 imagens rotuladas. "
                    "**Tarefa nova (destino):** dizer se o dígito é **par ou ímpar**, em **outras imagens** e com **poucos rótulos**. "
                    "O modelo de transferência reaproveita a camada oculta aprendida na origem (congelada) e treina só uma regressão logística por cima.")
        n = st.slider("Exemplos rotulados por classe (par / ímpar)", 2, 40, 5, key="t210n", help="Quantos exemplos com resposta existem para cada classe.")
        res = _experimento(n)
        fig, ax = ml.fig(7.4, 3.6)
        nomes = list(res); cores = [ml.CINZA, ml.AMBAR, ml.VERDE]
        ax.barh(nomes, [res[k][0] for k in nomes], xerr=[res[k][1] for k in nomes], color=cores, capsize=4)
        ax.set_xlim(.5, 1); ax.set_xlabel("acurácia no teste (média de 10 sorteios)"); ax.invert_yaxis()
        for i, k in enumerate(nomes): ax.text(res[k][0] + .01, i, f"{res[k][0]:.0%}", va="center")
        ml.mostrar(fig)
        st.caption("Com poucos rótulos, a base pré-treinada ganha: ela já aprendeu características úteis dos dígitos, e “par ou ímpar” vira quase linear nesse espaço. "
                   "Com mais exemplos rotulados as três abordagens se aproximam.")
        st.warning("**Transferência não é garantia.** Num teste que fiz ao montar esta parada, treinar só nos dígitos 0–4 e transferir para 5–9 **não** ajudou: "
                   "a regressão logística em pixels já era forte e as características aprendidas eram específicas demais. "
                   "A tarefa de origem precisa ser **rica e relacionada** à de destino — por isso o ImageNet (milhões de imagens variadas) funciona tão bem.")
    with t2:
        blocos = [("Bloco 1 (bordas, cores)", 1.8e3), ("Bloco 2 (texturas)", 2.2e4), ("Bloco 3 (formas)", 1.1e5), ("Bloco 4 (partes de objetos)", 6.5e5), ("Bloco 5 (objetos)", 2.4e6), ("Cabeça (sua tarefa)", 2.6e4)]
        n_cong = st.slider("Quantos blocos congelar (a partir da entrada)", 0, 5, 4, key="t210c", help="Blocos congelados não são treinados. Os da entrada vêm primeiro.")
        tot = sum(p for _, p in blocos); treinavel = sum(p for i, (_, p) in enumerate(blocos) if i >= n_cong)
        fig, ax = ml.fig(8, 3.4)
        for i, (nome, p) in enumerate(blocos):
            ax.barh([0], [p / tot * 100], left=[sum(q for _, q in blocos[:i]) / tot * 100], color="#cfc7b2" if i < n_cong else ml.VERDE, edgecolor="white")
        ax.set_yticks([]); ax.set_xlim(0, 100); ax.set_xlabel("% dos parâmetros (cinza = congelado, verde = treinável)")
        ml.mostrar(fig)
        k1, k2 = st.columns(2); k1.metric("Parâmetros treináveis", f"{treinavel:,.0f}".replace(",", ".")); k2.metric("Congelados", f"{tot - treinavel:,.0f}".replace(",", "."))
        st.caption("Ilustração conceitual com uma base fictícia em 5 blocos: quanto mais congelada, menos parâmetros para treinar (mais rápido e com menos risco de overfitting em poucos dados).")
    with t3:
        a, b = st.columns(2)
        dado = a.select_slider("Quantidade de dados", ["muito pouco", "pouco", "médio", "muito"], value="pouco", key="t210d")
        sim = b.select_slider("Parecido com o dataset original?", ["bem diferente", "diferente", "parecido", "muito parecido"], value="parecido", key="t210s")
        poucos = dado in ("muito pouco", "pouco"); parecido = sim in ("parecido", "muito parecido")
        if poucos and parecido:
            r, e = "Extração de características", "Congele a base inteira e treine só a cabeça. Ajuste fino arrisca overfitting com tão pouco dado."
        elif not poucos and parecido:
            r, e = "Fine-tuning das últimas camadas", "Há dado suficiente para adaptar as camadas finais, com taxa de aprendizado baixa."
        elif poucos and not parecido:
            r, e = "Extração com camadas intermediárias (e muita cautela)", "As camadas finais são muito específicas do original; use características mais genéricas e considere augmentation."
        else:
            r, e = "Fine-tuning mais profundo (ou treinar do zero)", "Com muito dado e domínio diferente, pode valer reaprender grande parte da rede."
        st.success(f"**Recomendação:** {r}"); st.write(e)


LESSON = Lesson(
    id="transfer-learning", trilha="t2", num=10, parte="Parte 3 · Redes neurais",
    titulo="Transfer learning",
    ideia="Aproveitar o que uma rede gigante já aprendeu para resolver o seu problema com pouco dado.",
    duracao="16 min", cards=CARDS, lab=lab, lab_titulo="Laboratório",
    lab_objetivo='Três abas.\n\n- **Aba 1:** um experimento real e pequeno com imagens de dígitos. A **tarefa de origem** é reconhecer os 10 dígitos. A **tarefa nova** é dizer se o dígito é par ou ímpar, em outras imagens, com poucos rótulos. O controle diz quantos exemplos rotulados por classe existem.\n- **Aba 2:** escolha quantos blocos de uma rede (fictícia) ficam congelados.\n- **Aba 3:** responda a duas perguntas sobre os seus dados e receba uma recomendação.',
    lab_observe='- **Aba 1:** com poucos rótulos, a base pré-treinada ganha das outras duas: ela já aprendeu características úteis dos dígitos. Com mais exemplos rotulados, as três abordagens se aproximam. Leia o aviso: **transferência não é garantia**.\n- **Aba 2:** quanto mais blocos congelados (cinza), menos parâmetros para treinar (verde).\n- **Aba 3:** a recomendação muda conforme a quantidade de dados e o quanto o problema se parece com o original.',
    quiz=[
        Q("O que é “congelar” camadas?", ["Apagar as camadas", "Impedir que seus pesos sejam atualizados no treino", "Reduzir a imagem", "Trocar o otimizador"], 1, "Os pesos ficam fixos."),
        Q("Pouco dado e um problema parecido com o ImageNet: qual a melhor estratégia?", ["Treinar do zero", "Extração de características com a base congelada", "Fine-tuning de tudo com taxa alta", "Não usar redes"], 1,
          "Evita overfitting e aproveita o que já foi aprendido."),
        Q("No fine-tuning, a taxa de aprendizado deve ser…", ["Alta", "Muito baixa", "Zero", "Aleatória"], 1, "Senão destrói os pesos pré-treinados."),
        Q("Qual arquitetura é conhecida pelas conexões que “pulam” camadas (residuais)?", ["VGG", "ResNet", "LeNet", "AlexNet"], 1, "As conexões residuais permitem redes muito profundas."),
        Q("O que é a “cabeça” de uma rede pré-treinada?",
          ["A primeira camada", "A última parte, que faz a classificação para as classes originais", "A camada de entrada", "O otimizador"], 1,
          "Na extração de características, ela é trocada por uma nova cabeça para as suas classes."),
    ],
    codigo='''
# Instale com: pip install tensorflow
import tensorflow as tf
from tensorflow.keras import layers

# Base pré-treinada no ImageNet, sem a "cabeça" de classificação
base = tf.keras.applications.MobileNetV2(weights="imagenet", include_top=False, input_shape=(160, 160, 3))
base.trainable = False                                    # 1) extração de características: base congelada

modelo = tf.keras.Sequential([
    layers.Input((160, 160, 3)),
    layers.Rescaling(1 / 127.5, offset=-1),               # o mesmo pré-processamento do MobileNetV2
    base,
    layers.GlobalAveragePooling2D(),
    layers.Dropout(0.2),
    layers.Dense(3, activation="softmax"),                # nova cabeça: 3 classes
])
modelo.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
# modelo.fit(treino, validation_data=validacao, epochs=5)

base.trainable = True                                     # 2) ajuste fino: descongela só as últimas camadas
for camada in base.layers[:-30]:
    camada.trainable = False
modelo.compile(optimizer=tf.keras.optimizers.Adam(1e-5), loss="sparse_categorical_crossentropy", metrics=["accuracy"])   # taxa minúscula
# modelo.fit(treino, validation_data=validacao, epochs=5)
''',
)
