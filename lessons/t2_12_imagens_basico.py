import numpy as np
import streamlit as st
from skimage import color, exposure, filters
from sklearn.datasets import load_sample_image

from core import ml
from core.lesson import Card, Lesson, Q

CARDS = [
    Card("O que são dados não estruturados",
         "Dados **estruturados** cabem numa tabela: cada coluna tem significado. **Não estruturados** — imagens, áudio, texto, vídeo — são sinais “crus”, sem colunas prontas. "
         "A maior parte dos dados do mundo é assim. O desafio: **transformar o sinal bruto em números que um modelo entenda**. "
         "Esse é o fio condutor desta trilha: **pré-processar → extrair características → modelar**."),
    Card("Uma imagem é uma matriz de números",
         "Uma imagem digital é uma **grade de pixels**. Em **tons de cinza**, cada pixel é um número (0 = preto … 255 = branco, com 8 bits). "
         "Em **cor**, cada pixel tem três números, um por **canal** (vermelho, verde, azul): a imagem vira um cubo **altura × largura × 3**. "
         "**Resolução** é a quantidade de pixels; **profundidade de bits** é quantos níveis cada valor pode ter.",
         destaque="Para o computador, ‘ver’ uma imagem é ler uma matriz (ou três)."),
    Card("Amostragem e quantização",
         "Digitalizar é fazer duas escolhas: **amostrar** (quantos pontos tomar da cena — a resolução) e **quantizar** (quantos níveis permitir em cada ponto — a profundidade). "
         "Poucos pixels deixam a imagem “quadriculada”; poucos níveis causam faixas visíveis. O mesmo vale para o áudio, adiante.", tipo="ideia"),
    Card("Espaços de cor",
         "RGB descreve a cor pela mistura de luz vermelha, verde e azul. Cuidado: a biblioteca **OpenCV** lê imagens em ordem **BGR**, e mostrá-las sem converter troca vermelho por azul — "
         "um erro clássico. Outros espaços: **HSV** (matiz, saturação, brilho), mais intuitivo para **segmentar por cor** (“tudo que é vermelho”), e **tons de cinza**, que simplificam muitas tarefas. "
         "A conversão para cinza pesa os canais pela sensibilidade do olho: $0{,}299R+0{,}587G+0{,}114B$.", tipo="cuidado"),
    Card("Brilho, contraste e histograma",
         "Ajuste linear: $g(x,y)=\\alpha\\,f(x,y)+\\beta$ — **α** controla o contraste (inclinação) e **β** o brilho (deslocamento). "
         "O **histograma** conta quantos pixels há em cada nível de cinza: imagem escura = picos à esquerda; baixo contraste = histograma estreito. "
         "A **equalização do histograma** espalha os níveis para realçar o contraste automaticamente.", tipo="formula"),
    Card("Limiarização (thresholding)",
         "Transforma a imagem em **preto e branco** decidindo, pixel a pixel: “acima do limiar = 1, abaixo = 0”. É a forma mais simples de **separar objeto e fundo**. "
         "O limiar pode ser escolhido à mão, **automaticamente (método de Otsu**, que procura o corte que melhor separa dois grupos do histograma) ou **adaptativo** (um limiar por região, bom com iluminação irregular).", tipo="ideia"),
    Card("Redimensionar e pré-processar",
         "Modelos pedem entradas de **tamanho fixo**: redimensione mantendo a proporção, normalize os valores (0–1 ou padronização) e, se preciso, converta para cinza. "
         "Reúna esses passos numa **função de pré-processamento reutilizável**: é o primeiro estágio de qualquer pipeline de visão computacional.", tipo="dica"),
]


@st.cache_data(show_spinner=False)
def _img(nome):
    return load_sample_image(nome)[::2, ::2].astype(float) / 255


def lab():
    t1, t2, t3, t4 = st.tabs(["🎨 Canais e espaços de cor", "☀️ Brilho, contraste, histograma", "⚫⚪ Limiarização", "🔬 Resolução e níveis"])
    nome = st.radio("Imagem de exemplo (do scikit-learn)", ["china.jpg", "flower.jpg"], horizontal=True, key="t212img")
    im = _img(nome)
    with t1:
        opc = st.selectbox("Mostrar", ["RGB original", "Canal R", "Canal G", "Canal B", "Tons de cinza (ponderado)", "Cinza (média simples)", "HSV: matiz (H)", "HSV: saturação (S)", "HSV: brilho (V)", "Troca BGR→RGB (o erro do OpenCV)"], key="t212c")
        hsv = color.rgb2hsv(im)
        saida = {"RGB original": im, "Canal R": im[..., 0], "Canal G": im[..., 1], "Canal B": im[..., 2],
                 "Tons de cinza (ponderado)": color.rgb2gray(im), "Cinza (média simples)": im.mean(2), "HSV: matiz (H)": hsv[..., 0],
                 "HSV: saturação (S)": hsv[..., 1], "HSV: brilho (V)": hsv[..., 2], "Troca BGR→RGB (o erro do OpenCV)": im[..., ::-1]}[opc]
        fig, (ax1, ax2) = ml.plt.subplots(1, 2, figsize=(10.5, 3.8))
        ax1.imshow(im); ax1.set_title("original"); ax2.imshow(saida, cmap=None if saida.ndim == 3 else "gray"); ax2.set_title(opc)
        for ax in (ax1, ax2): ax.axis("off")
        ml.mostrar(fig)
        st.caption(f"Formato do array: {im.shape} (altura × largura × canais), valores de 0 a 1. "
                   "O canal R fica claro onde há vermelho; no HSV, o matiz (H) identifica a cor independentemente do brilho. Na última opção, as cores se invertem (azuis viram vermelhos e vice-versa).")
    with t2:
        a, b, c = st.columns(3)
        alfa = a.slider("Contraste α", 0.3, 3.0, 1.0, 0.05, key="t212a"); beta = b.slider("Brilho β", -0.5, 0.5, 0.0, 0.02, key="t212b")
        eq = c.checkbox("Equalizar o histograma", key="t212eq")
        g = color.rgb2gray(im); out = np.clip(alfa * g + beta, 0, 1)
        if eq: out = exposure.equalize_hist(out)
        fig, axs = ml.plt.subplots(1, 3, figsize=(11.5, 3.5))
        axs[0].imshow(g, cmap="gray", vmin=0, vmax=1); axs[0].set_title("original (cinza)"); axs[1].imshow(out, cmap="gray", vmin=0, vmax=1); axs[1].set_title("resultado")
        axs[2].hist(g.ravel(), bins=64, range=(0, 1), alpha=.6, color=ml.CINZA, label="original"); axs[2].hist(out.ravel(), bins=64, range=(0, 1), alpha=.6, color=ml.AMBAR, label="resultado")
        axs[2].legend(); axs[2].set_title("Histogramas"); axs[0].axis("off"); axs[1].axis("off")
        ml.mostrar(fig)
        st.caption("β desloca o histograma inteiro (mais claro/escuro); α o estica ou comprime (contraste). Os valores que passam de 0–1 são cortados (saturam). A equalização distribui os níveis de forma mais uniforme.")
    with t3:
        a, b = st.columns(2)
        modo = a.selectbox("Método", ["Limiar manual", "Otsu (automático)", "Adaptativo (local)"], key="t212m"); inv = b.checkbox("Inverter", key="t212i")
        g = color.rgb2gray(im)
        if modo == "Limiar manual":
            t = st.slider("Limiar", 0.0, 1.0, 0.5, 0.01, key="t212t"); bw = g > t
        elif modo == "Otsu (automático)":
            t = filters.threshold_otsu(g); bw = g > t; st.info(f"Limiar de Otsu encontrado: **{t:.3f}**")
        else:
            bs = st.slider("Tamanho da vizinhança (ímpar)", 11, 101, 41, 2, key="t212bs"); bw = g > filters.threshold_local(g, bs, offset=0.02)
        if inv: bw = ~bw
        fig, (ax1, ax2) = ml.plt.subplots(1, 2, figsize=(10.5, 3.8))
        ax1.imshow(g, cmap="gray"); ax1.set_title("cinza"); ax2.imshow(bw, cmap="gray"); ax2.set_title(f"binária — {bw.mean():.0%} dos pixels brancos")
        for ax in (ax1, ax2): ax.axis("off")
        ml.mostrar(fig)
        st.caption("Com iluminação irregular, o limiar global perde detalhes; o adaptativo calcula um limiar por vizinhança e preserva melhor.")
    with t4:
        a, b = st.columns(2)
        lado = a.select_slider("Resolução (pixels no menor lado)", [8, 16, 32, 64, 128, 256], value=64, key="t212res"); bits = b.slider("Bits por canal", 1, 8, 8, key="t212bits")
        g = color.rgb2gray(im); h, w = g.shape; f = lado / min(h, w)
        nh, nw = max(2, int(h * f)), max(2, int(w * f))
        small = g[np.linspace(0, h - 1, nh).astype(int)][:, np.linspace(0, w - 1, nw).astype(int)]
        niveis = 2 ** bits; q = np.round(small * (niveis - 1)) / (niveis - 1)
        fig, ax = ml.fig(5.4, 4); ax.imshow(q, cmap="gray", interpolation="nearest"); ax.axis("off"); ax.set_title(f"{nh}×{nw} px · {niveis} níveis de cinza")
        ml.mostrar(fig)
        st.caption(f"Tamanho aproximado: {nh * nw * bits / 8 / 1024:.1f} KB sem compressão. Poucos pixels = imagem “quadriculada”; poucos bits = faixas (posterização).")


LESSON = Lesson(
    id="imagens-basico", trilha="t2", num=12, parte="Parte 4 · Dados não estruturados",
    titulo="Dados não estruturados e imagens digitais",
    ideia="Antes de qualquer modelo, um sinal bruto precisa virar números bem preparados.",
    duracao="20 min", cards=CARDS, lab=lab, lab_titulo="Laboratório",
    quiz=[
        Q("Qual o formato de uma imagem colorida de 200×300 pixels?", ["200×300", "200×300×3", "3×200", "600"], 1, "Altura × largura × 3 canais."),
        Q("Por que mostrar uma imagem lida pelo OpenCV sem converter pode gerar cores trocadas?", ["Ele lê em BGR e o matplotlib espera RGB", "A imagem está corrompida", "O OpenCV não lê cores", "Falta brilho"], 0,
          "É preciso converter BGR→RGB (cv2.cvtColor)."),
        Q("Em g = α·f + β, aumentar α…", ["Desloca o brilho", "Aumenta o contraste", "Troca o canal", "Reduz a resolução"], 1, "α é a inclinação: estica os níveis."),
        Q("O método de Otsu serve para…", ["Redimensionar", "Escolher um limiar de binarização automaticamente", "Remover ruído", "Converter para HSV"], 1, "Procura o corte que melhor separa dois grupos do histograma."),
    ],
    codigo='''
import cv2
import numpy as np
import matplotlib.pyplot as plt

img_bgr = cv2.imread("foto.jpg")                       # OpenCV lê em BGR!
img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)         # converter para exibir com matplotlib
cinza = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)

ajustada = cv2.convertScaleAbs(cinza, alpha=1.3, beta=20)       # contraste e brilho
equalizada = cv2.equalizeHist(cinza)
_, binaria = cv2.threshold(cinza, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
pequena = cv2.resize(cinza, (128, int(128 * cinza.shape[0] / cinza.shape[1])))   # mantendo a proporção

plt.figure(figsize=(12, 3))
for i, (t, im) in enumerate([("RGB", img), ("cinza", cinza), ("equalizada", equalizada), ("Otsu", binaria)], 1):
    plt.subplot(1, 4, i); plt.imshow(im, cmap=None if im.ndim == 3 else "gray"); plt.title(t); plt.axis("off")
plt.show()
''',
)
