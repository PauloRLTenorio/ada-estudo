import numpy as np
import streamlit as st
from scipy import ndimage
from scipy.signal import correlate2d
from skimage import color, feature, filters
from sklearn.datasets import load_sample_image

from core import ml
from core.lesson import Card, Lesson, Q

CARDS = [
    Card("Filtrar é combinar vizinhos",
         "Um **filtro espacial** troca o valor de cada pixel por uma **combinação dos pixels vizinhos**. A receita é uma pequena matriz, o **kernel**, que desliza pela imagem. "
         "Se você viu as CNNs (parada 9), é a mesma operação. A diferença é que aqui os kernels são **escritos à mão** para um objetivo conhecido, e lá eles são aprendidos.",
         destaque="Filtro = kernel que desliza e combina vizinhos."),
    Card("Suavização: média, gaussiano e mediana",
         "**Filtro de média:** cada pixel vira a média da vizinhança (kernel de 1/9 em 3×3). Remove ruído, mas **borra** as bordas.\n\n"
         "**Gaussiano:** uma média **ponderada**, com mais peso no centro. Borra de forma mais natural. O parâmetro **σ** controla o quanto.\n\n"
         "**Mediana:** troca o pixel pelo valor do **meio** da vizinhança (a mediana). Não é uma convolução, mas é **excelente contra ruído “sal e pimenta”** (pontinhos brancos e pretos soltos) e preserva melhor as bordas.", tipo="ideia"),
    Card("Realce (sharpen)",
         "Para **realçar detalhes**, usa-se um kernel que **amplifica o pixel central e subtrai os vizinhos**, como\n\n"
         "$$\\begin{bmatrix}0&-1&0\\\\-1&5&-1\\\\0&-1&0\\end{bmatrix}$$\n\n"
         "A soma dos pesos é 1 (preserva o brilho médio) e o contraste local aumenta. Efeito colateral: **amplifica o ruído**.", tipo="formula"),
    Card("Bordas: onde a intensidade muda",
         "Uma borda é uma região em que o brilho muda rápido, ou seja, onde o **gradiente** (a taxa de variação) é grande. O **operador de Sobel** calcula dois gradientes (horizontal e vertical) com kernels 3×3 e os combina:\n\n"
         "$$|\\nabla f|=\\sqrt{G_x^2+G_y^2}$$\n\n"
         "O **Laplaciano** usa a variação da variação e é muito sensível a ruído. Por isso, **suavize antes** de detectar bordas.", tipo="formula"),
    Card("Canny: o detector clássico",
         "O **Canny** refina o Sobel em quatro etapas: (1) **suavização gaussiana**; (2) cálculo do **gradiente**; (3) **supressão de não máximos** (afina as bordas a 1 pixel); "
         "(4) **limiarização por histerese**: dois limiares, em que as bordas fortes são mantidas e as fracas só ficam se estiverem ligadas a fortes. Resultado: linhas finas e contínuas.",
         tipo="ideia", destaque="Parâmetros: o σ do gaussiano e os limiares baixo e alto."),
    Card("Montando um mini-editor",
         "Combinando essas peças você monta um **pipeline de pré-processamento**: converter para cinza → suavizar → realçar ou detectar bordas → limiarizar. "
         "Ajuste cada passo olhando o resultado (**ajuste iterativo**), porque os parâmetros dependem da imagem.", tipo="dica"),
]

PRESETS = {
    "Identidade": [[0, 0, 0], [0, 1, 0], [0, 0, 0]], "Média 3×3": [[1, 1, 1], [1, 1, 1], [1, 1, 1]], "Gaussiano 3×3": [[1, 2, 1], [2, 4, 2], [1, 2, 1]],
    "Sharpen": [[0, -1, 0], [-1, 5, -1], [0, -1, 0]], "Sobel X (borda vertical)": [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], "Sobel Y (borda horizontal)": [[-1, -2, -1], [0, 0, 0], [1, 2, 1]],
    "Laplaciano": [[0, 1, 0], [1, -4, 1], [0, 1, 0]], "Relevo (emboss)": [[-2, -1, 0], [-1, 1, 1], [0, 1, 2]],
}


@st.cache_data(show_spinner=False)
def _gray():
    return color.rgb2gray(load_sample_image("china.jpg")[::2, ::2].astype(float) / 255)[20:200, 40:260]


def lab():
    g = _gray()
    t1, t2, t3 = st.tabs(["🛠️ Editor de kernel 3×3", "🧂 Ruído × suavização", "✏️ Bordas: Sobel, Laplaciano, Canny"])
    with t1:
        preset = st.selectbox("Comece de um preset", list(PRESETS), index=4, key="t213p")
        if st.session_state.get("_t213_ultimo") != preset:
            for i in range(9):
                st.session_state[f"t213k{i}"] = float(np.array(PRESETS[preset]).ravel()[i])
            st.session_state["_t213_ultimo"] = preset
        cols = st.columns(3); k = np.zeros(9)
        for i in range(9):
            k[i] = cols[i % 3].number_input(f"k{i // 3}{i % 3}", step=1.0, key=f"t213k{i}")
        K = k.reshape(3, 3); norm = st.checkbox("Normalizar (dividir pela soma, se ≠ 0)", value=preset in ("Média 3×3", "Gaussiano 3×3"), key="t213n", help="Mantém o brilho médio da imagem ao dividir o kernel pela soma dos seus pesos.")
        if norm and abs(K.sum()) > 1e-9: K = K / K.sum()
        out = correlate2d(g, K, mode="same", boundary="symm")
        vis = np.clip(np.abs(out), 0, 1) if abs(K.sum()) < .5 else np.clip(out, 0, 1)   # soma ~0: mostra só as variações (bordas)
        fig, (ax1, ax2) = ml.plt.subplots(1, 2, figsize=(10.5, 3.8)); ax1.imshow(g, cmap="gray"); ax1.set_title("original"); ax2.imshow(vis, cmap="gray", vmin=0, vmax=1); ax2.set_title(f"resultado (soma dos pesos = {K.sum():.2f})")
        for ax in (ax1, ax2): ax.axis("off")
        ml.mostrar(fig)
        st.caption("Soma dos pesos = 1 mantém o brilho; soma 0 (Sobel, Laplaciano) deixa só as variações (bordas), mostradas em módulo. Invente seu kernel!")
    with t2:
        a, b, c = st.columns(3)
        tipo = a.selectbox("Ruído", ["Sal e pimenta", "Gaussiano"], key="t213r"); quant = b.slider("Intensidade", 0.01, 0.3, 0.08, 0.01, key="t213q", help="A quantidade de ruído acrescentado.")
        filt = c.selectbox("Filtro", ["Nenhum", "Média", "Gaussiano", "Mediana"], index=3, key="t213f"); tam = st.slider("Tamanho/σ", 1, 7, 3, key="t213s", help="A força do filtro: maior borra mais.")
        rng = np.random.default_rng(0); n = g.copy()
        if tipo == "Sal e pimenta":
            m = rng.random(g.shape); n[m < quant / 2] = 0; n[m > 1 - quant / 2] = 1
        else:
            n = np.clip(g + rng.normal(0, quant * 1.2, g.shape), 0, 1)
        f_ = {"Nenhum": n, "Média": ndimage.uniform_filter(n, tam), "Gaussiano": ndimage.gaussian_filter(n, tam / 3), "Mediana": ndimage.median_filter(n, tam)}[filt]
        mse = lambda x: float(np.mean((x - g) ** 2))
        fig, axs = ml.plt.subplots(1, 3, figsize=(11.5, 3.6))
        for ax, im_, t in zip(axs, [g, n, f_], ["original", f"com ruído (MSE {mse(n):.4f})", f"{filt} (MSE {mse(f_):.4f})"]): ax.imshow(im_, cmap="gray", vmin=0, vmax=1); ax.set_title(t); ax.axis("off")
        ml.mostrar(fig)
        if filt != "Nenhum" and mse(f_) > mse(n):
            st.info("Aqui o filtro **piorou** o MSE: o borrão que ele causa custou mais do que o ruído removido. Com pouco ruído, suavizar demais não compensa.")
        st.caption("Em **sal e pimenta**, a mediana é a melhor opção (elimina os pontos extremos e preserva as bordas) e a média só dilui o ruído (mancha). "
                   "Em ruído **gaussiano** fraco, qualquer suavização borra os detalhes e pode até piorar o MSE; aumente a intensidade do ruído para ver o filtro compensar. "
                   "Compare os MSE (menor = mais perto do original).")
    with t3:
        a, b, c = st.columns(3)
        sig = a.slider("σ da suavização prévia", 0.0, 4.0, 1.0, 0.25, key="t213sg", help="O quanto suavizar antes de detectar as bordas."); met = b.selectbox("Detector", ["Sobel", "Laplaciano", "Canny"], index=2, key="t213d")
        lo = c.slider("Canny: limiar baixo", 0.01, 0.3, 0.05, 0.01, key="t213lo", help="Bordas fracas só ficam se estiverem ligadas a bordas fortes."); hi = st.slider("Canny: limiar alto", 0.05, 0.6, 0.15, 0.01, key="t213hi", disabled=met != "Canny", help="Acima deste valor, a borda é considerada forte.")
        s = ndimage.gaussian_filter(g, sig) if sig > 0 else g
        if met == "Sobel": e = filters.sobel(s)
        elif met == "Laplaciano": e = np.abs(ndimage.laplace(s))
        else: e = feature.canny(g, sigma=max(sig, .1), low_threshold=lo, high_threshold=max(hi, lo + .01))
        fig, (ax1, ax2) = ml.plt.subplots(1, 2, figsize=(10.5, 3.8)); ax1.imshow(g, cmap="gray"); ax1.set_title("original")
        ax2.imshow(e / e.max() if e.dtype != bool and e.max() > 0 else e, cmap="gray"); ax2.set_title(met)
        for ax in (ax1, ax2): ax.axis("off")
        ml.mostrar(fig)
        st.caption("Aumente σ: menos ruído e menos detalhes. O Canny entrega linhas finas; **limiar baixo** demais gera bordas fracas por toda parte, **alto** demais perde contornos.")


LESSON = Lesson(
    id="filtros-bordas", trilha="t2", num=13, parte="Parte 4 · Dados não estruturados",
    titulo="Convoluções, filtros e detecção de bordas",
    ideia="Kernels à mão para suavizar, realçar e achar contornos — o ‘avô’ das camadas das CNNs.",
    duracao="20 min", cards=CARDS, lab=lab, lab_titulo="Laboratório",
    lab_objetivo='Três abas.\n\n- **Aba 1:** edite um kernel 3×3. Comece de um *preset* e mude os 9 números. *Normalizar* divide o kernel pela soma dos pesos.\n- **Aba 2:** acrescente ruído (*Sal e pimenta* ou *Gaussiano*), com certa *Intensidade*, e tente limpar com *Média*, *Gaussiano* ou *Mediana*. *Tamanho/σ* regula a força do filtro.\n- **Aba 3:** detecte bordas com *Sobel*, *Laplaciano* ou *Canny*. *σ da suavização prévia* e os limiares do Canny ajustam o resultado.',
    lab_observe='- **Aba 1:** soma dos pesos = 1 mantém o brilho. Soma 0 (Sobel, Laplaciano) deixa só as variações, ou seja, as bordas. Invente o seu kernel!\n- **Aba 2:** em *sal e pimenta*, a mediana vai melhor, e a média só dilui o ruído. Compare o MSE (menor = mais perto do original). Em ruído fraco, suavizar pode até piorar.\n- **Aba 3:** aumente o σ: menos ruído e menos detalhes. O Canny dá linhas finas. Limiar baixo demais gera bordas fracas por toda parte; alto demais perde contornos.',
    quiz=[
        Q("Qual filtro é mais indicado contra o ruído “sal e pimenta”?", ["Média", "Mediana", "Sobel", "Sharpen"], 1, "A mediana ignora valores extremos isolados."),
        Q("A soma dos pesos de um kernel de realce (sharpen) normalmente é…", ["0", "1", "−1", "9"], 1, "Preserva o brilho médio da imagem."),
        Q("O Sobel mede…", ["A média local", "O gradiente (mudança de intensidade) em x e em y", "A cor dominante", "O histograma"], 1, "Magnitude = √(Gx² + Gy²)."),
        Q("Por que suavizar antes de detectar bordas?", ["Para escurecer a imagem", "Porque o detector amplifica o ruído, gerando bordas falsas", "Para mudar o espaço de cor", "Por convenção"], 1,
          "Detectores de borda são sensíveis a ruído."),
        Q("Na histerese do Canny…", ["Usa-se um único limiar", "Bordas fracas só permanecem se estiverem ligadas a bordas fortes", "Remove-se a cor", "Aplica-se dropout"], 1, "São dois limiares: baixo e alto."),
    ],
    codigo='''
import cv2                                              # instale com: pip install opencv-python
import numpy as np

cinza = cv2.imread("foto.jpg", cv2.IMREAD_GRAYSCALE)   # lê a imagem já em tons de cinza

media = cv2.blur(cinza, (5, 5))                         # filtro de média 5x5
gauss = cv2.GaussianBlur(cinza, (5, 5), sigmaX=1.2)     # filtro gaussiano
mediana = cv2.medianBlur(cinza, 5)                      # mediana: ótima para sal e pimenta

kernel_sharpen = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], np.float32)
nitida = cv2.filter2D(cinza, -1, kernel_sharpen)        # aplica qualquer kernel que você criar

gx = cv2.Sobel(gauss, cv2.CV_64F, 1, 0, ksize=3)        # gradiente na horizontal
gy = cv2.Sobel(gauss, cv2.CV_64F, 0, 1, ksize=3)        # gradiente na vertical
sobel = cv2.convertScaleAbs(np.hypot(gx, gy))           # combina os dois
canny = cv2.Canny(gauss, threshold1=50, threshold2=150) # limiar baixo e alto (histerese)
''',
)
