import numpy as np
import streamlit as st
from scipy.signal import correlate2d
from sklearn.datasets import load_sample_image

from core import ml
from core.lesson import Card, Lesson, Q

CARDS = [
    Card("Por que não um MLP para imagens?",
         "Uma foto colorida de 224×224 tem **150.528 números** (cada **pixel**, ou pontinho, tem 3 cores). Ligar cada um a 1.000 neurônios daria ~150 milhões de pesos só na primeira camada. "
         "Pior: o MLP **ignora a vizinhança**, e embaralhar os pixels não mudaria nada para ele. Em imagens, quem está **perto** importa, e um padrão (um olho, uma borda) é o mesmo **onde quer que apareça**.",
         destaque="Imagem pede um modelo que entenda vizinhança e posição."),
    Card("Filtros e convolução",
         "Uma **convolução** desliza uma janelinha numérica, o **filtro** (ou *kernel*, por exemplo 3×3), pela imagem. Em cada posição, multiplica número a número e **soma**, "
         "produzindo um valor do **mapa de características** (*feature map*).\n\n"
         "Filtros diferentes detectam coisas diferentes: bordas verticais, horizontais, texturas. Numa **CNN** (rede neural convolucional), **os valores dos filtros são aprendidos**, não escritos à mão.",
         destaque="Os mesmos pesos varrem a imagem toda: poucos parâmetros e o mesmo padrão é achado em qualquer lugar."),
    Card("Stride, padding e tamanho da saída",
         "- **Stride:** de quantos pixels o filtro salta a cada passo (stride 2 reduz o mapa pela metade).\n"
         "- **Padding:** uma borda de zeros em volta da imagem, para o mapa não encolher (`same`) ou deixar encolher (`valid`).\n\n"
         "Tamanho da saída em cada dimensão, com entrada $n$, filtro $f$, padding $p$ e stride $s$:\n\n"
         "$$\\left\\lfloor\\frac{n-f+2p}{s}\\right\\rfloor+1$$\n\n"
         "(Os colchetes ⌊ ⌋ significam arredondar para baixo.)", tipo="formula"),
    Card("Muitos filtros e imagens coloridas",
         "Uma imagem colorida tem 3 **canais** (vermelho, verde e azul). O filtro passa a ser um **cubo** 3×3×3 que cobre os três canais ao mesmo tempo e gera **um** mapa. "
         "Uma camada convolucional usa **dezenas de filtros** e produz uma pilha de mapas: a profundidade da saída é o número de filtros.\n\n"
         "Parâmetros da camada: $(f\\cdot f\\cdot C_{in}+1)\\cdot N_{filtros}$, em que o +1 é o viés.", tipo="formula"),
    Card("Pooling: resumir e ganhar tolerância",
         "O **max pooling** (por exemplo, 2×2) pega o **maior valor** de cada janela e reduz o mapa pela metade. Isso diminui o custo e dá **tolerância a pequenos deslocamentos**: "
         "se a borda se mexeu um pixel, o máximo da janela continua o mesmo. Ele não tem parâmetros para aprender.", tipo="ideia"),
    Card("A arquitetura típica",
         "`[Conv → ReLU → Pool]` repetido algumas vezes, depois `Flatten → Dense → Softmax` (o *Flatten* estica o mapa em uma linha de números).\n\n"
         "As primeiras camadas aprendem **bordas e cores**. As do meio, **texturas e partes**. As finais, **objetos**. "
         "É uma hierarquia de características aprendida de ponta a ponta, o que antes era trabalho manual.", tipo="ideia"),
    Card("Na prática",
         "As entradas costumam ser **normalizadas** (pixels divididos por 255, para ficar entre 0 e 1). Use **data augmentation**, **dropout** e **BatchNorm** (parada anterior), "
         "e considere **transfer learning** (próxima parada) quando houver poucos dados. MNIST (dígitos escritos à mão) e Fashion-MNIST são os “Olá, mundo” das CNNs.", tipo="dica"),
]

FILTROS = {
    "Borda vertical (Sobel x)": np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], float),
    "Borda horizontal (Sobel y)": np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], float),
    "Desfoque (média 3×3)": np.ones((3, 3)) / 9,
    "Realce (sharpen)": np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], float),
    "Identidade": np.array([[0, 0, 0], [0, 1, 0], [0, 0, 0]], float),
}


@st.cache_data(show_spinner=False)
def _imagem():
    im = load_sample_image("china.jpg")[::2, ::2].astype(float) / 255
    return im.mean(2)[20:200, 40:260]


def maxpool(A, k=2):
    h, w = (A.shape[0] // k) * k, (A.shape[1] // k) * k
    return A[:h, :w].reshape(h // k, k, w // k, k).max((1, 3))


def lab():
    t1, t2, t3 = st.tabs(["🔬 Convolução passo a passo", "🖼️ Filtros numa imagem real", "🧮 Calculadora de formas e parâmetros"])
    with t1:
        im = np.array([[0, 0, 0, 1, 1, 1], [0, 0, 0, 1, 1, 1], [0, 0, 0, 1, 1, 1], [0, 0, 0, 1, 1, 1], [0, 0, 0, 1, 1, 1], [0, 0, 0, 1, 1, 1]], float)
        k = FILTROS["Borda vertical (Sobel x)"]
        out = correlate2d(im, k, mode="valid")
        pos = st.slider("Posição do filtro (0 a 15)", 0, 15, 2, key="t209pos", help="Move a janela do filtro pela imagem, uma posição por vez.")
        i, j = divmod(pos, 4)
        janela = im[i:i + 3, j:j + 3]; prod = janela * k
        fig, (a1, a2, a3) = ml.plt.subplots(1, 3, figsize=(10.5, 3.5))
        a1.imshow(im, cmap="gray_r", vmin=0, vmax=1); a1.add_patch(ml.plt.Rectangle((j - .5, i - .5), 3, 3, fill=False, ec=ml.AMBAR, lw=3)); a1.set_title("Imagem 6×6 (preto = 1)")
        a2.imshow(k, cmap="PiYG", vmin=-2, vmax=2)
        for (r, c), v in np.ndenumerate(k): a2.text(c, r, int(v), ha="center", va="center")
        a2.set_title("Filtro 3×3 (borda vertical)")
        a3.imshow(out, cmap="PuOr_r", vmin=-4, vmax=4); a3.add_patch(ml.plt.Rectangle((j - .5, i - .5), 1, 1, fill=False, ec=ml.AMBAR, lw=3)); a3.set_title("Mapa de características 4×4")
        for ax in (a1, a2, a3): ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        for (r, c), v in np.ndenumerate(out): a3.text(c, r, int(v), ha="center", va="center", fontsize=9)
        ml.mostrar(fig)
        st.markdown(f"**Cálculo na posição ({i}, {j}):** soma de `janela × filtro` = **{prod.sum():.0f}**")
        st.code("\n".join("   ".join(f"{janela[r, c]:.0f}×({k[r, c]:+.0f})" for c in range(3)) for r in range(3)), language="text")
        st.caption("Onde a imagem muda de claro para escuro, o filtro dá valor **alto** (módulo grande); em regiões uniformes dá **zero**. É assim que se detecta uma borda.")
    with t2:
        a, b = st.columns(2)
        nome = a.selectbox("Filtro", list(FILTROS), key="t209f"); pool = b.checkbox("Aplicar ReLU + max pooling 2×2", key="t209p", help="Zera os valores negativos (ReLU) e reduz o mapa pela metade (max pooling).")
        im = _imagem(); fm = correlate2d(im, FILTROS[nome], mode="same", boundary="symm")
        if pool: fm = maxpool(np.maximum(0, fm))
        fig, (ax1, ax2) = ml.plt.subplots(1, 2, figsize=(10.5, 3.8))
        ax1.imshow(im, cmap="gray"); ax1.set_title(f"Entrada {im.shape[0]}×{im.shape[1]}"); ax2.imshow(fm, cmap="gray"); ax2.set_title(f"Mapa de características {fm.shape[0]}×{fm.shape[1]}")
        for ax in (ax1, ax2): ax.axis("off")
        ml.mostrar(fig)
        st.caption("Os filtros de Sobel realçam bordas em uma direção; o desfoque suaviza; o sharpen reforça detalhes. O pooling reduz o tamanho preservando as respostas fortes.")
    with t3:
        c1, c2, c3, c4 = st.columns(4)
        n = c1.number_input("Entrada (n×n)", 8, 512, 28, key="t209n"); fsz = c2.number_input("Filtro (f×f)", 1, 11, 3, key="t209fs")
        pad = c3.number_input("Padding", 0, 5, 0, key="t209pd"); stv = c4.number_input("Stride", 1, 4, 1, key="t209st")
        d1, d2 = st.columns(2); cin = d1.number_input("Canais de entrada", 1, 512, 1, key="t209ci"); nf = d2.number_input("Nº de filtros", 1, 512, 16, key="t209nf")
        saida = (n - fsz + 2 * pad) // stv + 1
        if saida < 1:
            st.error("Combinação inválida: o filtro não cabe na entrada.")
        else:
            params = (fsz * fsz * cin + 1) * nf
            k1, k2, k3 = st.columns(3)
            k1.metric("Forma da saída", f"{saida}×{saida}×{nf}"); k2.metric("Parâmetros da camada", f"{params:,}".replace(",", "."))
            denso = (n * n * cin) * (saida * saida * nf)
            k3.metric("Se fosse uma camada densa", f"{denso:,}".replace(",", "."), help="Todos os pixels ligados a todos os neurônios de saída")
            st.caption(f"Fórmula: ⌊({n} − {fsz} + 2·{pad}) / {stv}⌋ + 1 = {saida}. Compare os parâmetros com os da camada densa equivalente: a convolução compartilha pesos e economiza ordens de grandeza.")


LESSON = Lesson(
    id="cnn", trilha="t2", num=9, parte="Parte 3 · Redes neurais",
    titulo="Redes neurais convolucionais (CNNs)",
    ideia="Filtros que deslizam pela imagem e aprendem sozinhos o que procurar: bordas, texturas, objetos.",
    duracao="22 min", cards=CARDS, lab=lab, lab_titulo="Laboratório",
    lab_objetivo='Três abas.\n\n- **Aba 1:** uma convolução em câmera lenta numa imagem 6×6 com uma borda vertical. O controle *Posição do filtro* move a janela laranja e mostra a conta feita.\n- **Aba 2:** filtros numa imagem real. Escolha o *Filtro* e, se quiser, aplique ReLU e max pooling.\n- **Aba 3:** calculadora de formas. Mude a entrada, o filtro, o padding, o stride, os canais e o número de filtros.',
    lab_observe='- **Aba 1:** onde a imagem passa de claro para escuro, o filtro dá um valor **grande** (em módulo). Em regiões uniformes, dá **zero**. É assim que uma borda é detectada.\n- **Aba 2:** o Sobel realça bordas em uma direção, o desfoque suaviza e o sharpen reforça detalhes. O pooling reduz o tamanho e preserva as respostas fortes.\n- **Aba 3:** compare os parâmetros da convolução com os da camada densa equivalente: o compartilhamento de pesos economiza ordens de grandeza.',
    quiz=[
        Q("Qual a vantagem do compartilhamento de pesos em uma convolução?", ["Mais parâmetros", "Poucos parâmetros e detecção do mesmo padrão em qualquer posição", "Menos camadas", "Não precisa de dados"], 1,
          "O mesmo filtro varre a imagem toda."),
        Q("Entrada 28×28, filtro 3×3, padding 0, stride 1. Qual o tamanho da saída?", ["28×28", "26×26", "25×25", "14×14"], 1, "(28 − 3 + 0)/1 + 1 = 26."),
        Q("O max pooling 2×2…", ["Tem pesos aprendidos", "Reduz o mapa pela metade, ficando com o maior valor de cada janela", "Aumenta a imagem", "Remove canais"], 1, "Reduz o custo e dá tolerância a pequenos deslocamentos."),
        Q("Quantos parâmetros tem uma camada convolucional com 16 filtros 3×3 sobre uma entrada de 1 canal (com viés)?", ["144", "160", "9", "16"], 1, "(3·3·1 + 1) · 16 = 160."),
        Q("O que significa o filtro aprender em uma CNN?",
          ["Os números do filtro são ajustados no treino", "Alguém desenha o filtro à mão", "O filtro some no fim do treino", "O filtro vira o rótulo"], 0,
          "Os valores do filtro são parâmetros, ajustados pelo mesmo treino de qualquer rede."),
    ],
    codigo='''
# Instale com: pip install tensorflow
import tensorflow as tf
from tensorflow.keras import layers

# MNIST: imagens 28x28 de dígitos escritos à mão. Dividimos por 255 para os pixels ficarem entre 0 e 1
(X_tr, y_tr), (X_te, y_te) = tf.keras.datasets.mnist.load_data()
X_tr, X_te = X_tr[..., None] / 255.0, X_te[..., None] / 255.0

cnn = tf.keras.Sequential([
    layers.Input((28, 28, 1)),
    layers.Conv2D(16, 3, activation="relu"),     # 16 filtros 3x3 → saída 26x26x16 (160 parâmetros)
    layers.MaxPooling2D(2),                      # reduz pela metade → 13x13x16
    layers.Conv2D(32, 3, activation="relu"),     # 32 filtros → 11x11x32
    layers.MaxPooling2D(2),                      # → 5x5x32
    layers.Flatten(),                            # estica o mapa em uma linha de números
    layers.Dropout(0.3),
    layers.Dense(10, activation="softmax"),      # 10 classes (os dígitos 0 a 9)
])
cnn.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
cnn.summary()
cnn.fit(X_tr, y_tr, epochs=5, validation_split=0.1, batch_size=64)
print("teste:", cnn.evaluate(X_te, y_te, verbose=0)[1])
''',
)
