import numpy as np
import pandas as pd
import streamlit as st
from scipy import ndimage
from skimage import color, feature
from skimage.transform import resize
from sklearn.datasets import load_digits, load_sample_image
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from core import ml
from core.lesson import Card, Lesson, Q

CARDS = [
    Card("O que fazer com uma imagem para um modelo clássico?",
         "Dá para entregar os **pixels crus** (uma imagem 28×28 vira 784 colunas), mas isso ignora a vizinhança e é frágil: deslocar o objeto 1 pixel muda quase todas as colunas. "
         "A alternativa clássica é **extrair características** (*features*) que resumem a imagem de forma mais estável, e só então usar um SVM, uma Random Forest etc.",
         destaque="Pipeline clássico: imagem → pré-processamento → características → modelo."),
    Card("HOG: histograma de gradientes orientados",
         "O **HOG** descreve **a forma** pela direção das bordas:\n\n"
         "1. Calcula o **gradiente** (direção e intensidade das bordas, como na parada 13) em cada pixel.\n"
         "2. Divide a imagem em **células** (por exemplo, 8×8 pixels) e faz, em cada uma, um **histograma de orientações** (por exemplo, 9 faixas de ângulo).\n"
         "3. Agrupa células em **blocos** e **normaliza** (tolera mudanças de iluminação).\n"
         "4. Junta tudo em um vetor de números.\n\n"
         "Parâmetros: `orientations`, `pixels_per_cell`, `cells_per_block`. Foi o rei da detecção de pedestres antes das CNNs.", tipo="formula"),
    Card("Como o tamanho do vetor é calculado",
         "Com uma imagem de $H\\times W$ pixels, células de $c\\times c$ pixels, blocos de $b\\times b$ células e $o$ orientações:\n\n"
         "$$\\text{tamanho}=\\Big(\\tfrac{H}{c}-b+1\\Big)\\Big(\\tfrac{W}{c}-b+1\\Big)\\cdot b^2\\cdot o$$\n\n"
         "Células menores capturam **detalhes finos** (vetor maior, mais sensível a ruído). Células maiores resumem **formas gerais**.", tipo="formula"),
    Card("Pontos de interesse: ORB",
         "Outra família de características procura **pontos-chave** (cantos e pontos distintivos) e descreve a vizinhança de cada um. O **ORB** faz isso de forma rápida, "
         "com descrições feitas de bits (0 e 1). Ele serve para **casar imagens** (reconhecer o mesmo objeto de ângulos diferentes) e para montar panoramas.",
         tipo="ideia"),
    Card("Clássico × Deep Learning",
         "- **Clássico (características + SVM ou floresta):** poucos dados, rápido de treinar, explicável, roda em CPU. Mas **você** projeta as características.\n"
         "- **Deep Learning (CNN):** **aprende** as características direto dos pixels. Precisa de mais dados e computação, e ganha com imagens complexas.\n\n"
         "Regra prática: dados pequenos e problema simples, use o clássico. Muitos dados e muita variação, use uma CNN (ou transfer learning).", tipo="dica"),
    Card("Cuidados de avaliação",
         "Imagens do mesmo objeto, paciente ou cena **não podem** estar ao mesmo tempo no treino e no teste (vazamento). Separe por **grupo**. "
         "Padronize as características antes de SVMs e redes, e compare sempre com um baseline simples (por exemplo, pixels crus + modelo linear).", tipo="cuidado"),
]


@st.cache_data(show_spinner=False)
def _digits():
    d = load_digits(); return d.images / 16.0, d.target


def _hog(im, up, ppc, cpb, ori):
    if up != 8: im = resize(im, (up, up), order=1)
    return feature.hog(im, orientations=ori, pixels_per_cell=(ppc, ppc), cells_per_block=(cpb, cpb))


@st.cache_data(show_spinner="Extraindo características e treinando…")
def _comparar(up, ppc, cpb, ori):
    imgs, y = _digits(); tr, te = train_test_split(np.arange(len(y)), test_size=.3, stratify=y, random_state=0)
    r = np.random.default_rng(0)
    deslocadas = np.array([ndimage.shift(imgs[i], (r.integers(-1, 2), r.integers(-1, 2)), mode="constant") for i in te])
    Xp = imgs.reshape(len(imgs), -1)
    m = make_pipeline(StandardScaler(), SVC()).fit(Xp[tr], y[tr])
    pix = (m.score(Xp[te], y[te]), m.score(deslocadas.reshape(len(te), -1), y[te]))
    Xh = np.array([_hog(i, up, ppc, cpb, ori) for i in imgs]); Xs = np.array([_hog(i, up, ppc, cpb, ori) for i in deslocadas])
    m2 = make_pipeline(StandardScaler(), SVC()).fit(Xh[tr], y[tr])
    return pix, (m2.score(Xh[te], y[te]), m2.score(Xs, y[te])), Xh.shape[1]


def lab():
    t1, t2, t3 = st.tabs(["👁️ Como o HOG enxerga", "⚔️ Pixels × HOG (dígitos)", "📍 Pontos-chave ORB"])
    with t1:
        imgs, y = _digits()
        a, b, c, d = st.columns(4)
        idx = a.slider("Dígito nº", 0, 60, 3, key="t214i", help="Escolhe qual imagem de dígito mostrar."); ppc = b.select_slider("pixels_per_cell", [2, 4, 8], value=4, key="t214p", help="Tamanho de cada célula, em pixels.")
        cpb = c.select_slider("cells_per_block", [1, 2, 3], value=2, key="t214c", help="Quantas células (por lado) formam um bloco."); ori = d.slider("orientations", 4, 12, 9, key="t214o", help="Em quantas faixas de ângulo o histograma de cada célula é dividido.")
        im = resize(imgs[idx], (32, 32), order=1)
        vec, vis = feature.hog(im, orientations=ori, pixels_per_cell=(ppc, ppc), cells_per_block=(cpb, cpb), visualize=True)
        fig, (ax1, ax2) = ml.plt.subplots(1, 2, figsize=(8.5, 4)); ax1.imshow(im, cmap="gray_r"); ax1.set_title(f"dígito {y[idx]} (ampliado para 32×32)"); ax2.imshow(vis, cmap="gray"); ax2.set_title(f"HOG — {len(vec)} números")
        for ax in (ax1, ax2): ax.axis("off")
        ml.mostrar(fig)
        n_c = 32 // ppc; esperado = (n_c - cpb + 1) ** 2 * cpb ** 2 * ori
        st.caption(f"Tamanho = ({n_c}−{cpb}+1)² × {cpb}² × {ori} = **{esperado}** ✔ (confere com {len(vec)}). Os traços claros indicam a orientação dominante das bordas em cada célula; "
                   "células menores dão um vetor maior e mais detalhado.")
    with t2:
        st.markdown("Mesmo classificador (SVM) alimentado por **pixels crus** ou por **HOG**. Testamos em imagens **limpas** e em imagens **deslocadas de ±1 pixel** (como um objeto fora do centro).")
        a, b, c, d = st.columns(4)
        up = a.select_slider("Ampliar para (px)", [8, 16, 24], value=16, key="t214u", help="Tamanho da imagem antes de calcular o HOG."); ppc = b.select_slider("pixels_per_cell", [2, 4, 6], value=4, key="t214pp", help="Tamanho de cada célula, em pixels.")
        cpb = c.select_slider("cells_per_block", [1, 2], value=2, key="t214cc"); ori = d.slider("orientations", 6, 12, 9, key="t214oo")
        if up % ppc != 0 or (up // ppc) < cpb:
            st.warning("Combinação inválida: o tamanho da imagem precisa ser divisível pelo tamanho da célula (e caber o bloco). Ajuste os controles.")
        else:
            (p_l, p_s), (h_l, h_s), dim = _comparar(up, ppc, cpb, ori)
            df = pd.DataFrame({"Representação": ["Pixels crus (64 colunas)", f"HOG ({dim} colunas)"], "Imagens limpas": [f"{p_l:.1%}", f"{h_l:.1%}"], "Deslocadas ±1 px": [f"{p_s:.1%}", f"{h_s:.1%}"]})
            st.dataframe(df, width="stretch", hide_index=True)
            fig, ax = ml.fig(7, 3.2)
            xs = np.arange(2); ax.bar(xs - .2, [p_l, p_s], .4, color=ml.CINZA, label="pixels"); ax.bar(xs + .2, [h_l, h_s], .4, color=ml.VERDE, label="HOG")
            ax.set_xticks(xs); ax.set_xticklabels(["limpas", "deslocadas ±1 px"]); ax.set_ylim(0, 1.05); ax.set_ylabel("acurácia no teste"); ax.legend()
            ml.mostrar(fig)
            st.caption("Com a configuração padrão (16 px, células 4, blocos 2, 9 orientações), o HOG **empata** com os pixels em imagens limpas e fica **muito mais robusto** ao deslocamento. "
                       "Mas não é mágica: com células grandes demais sobre imagens minúsculas (ex.: 8 px, células 4, bloco 1) ele **perde** para os pixels, porque joga informação fora.")
    with t3:
        a, b = st.columns(2)
        n = a.slider("Nº máximo de keypoints", 20, 300, 80, 10, key="t214n", help="Quantos pontos-chave, no máximo, o ORB procura."); nome = b.radio("Imagem", ["china.jpg", "flower.jpg"], horizontal=True, key="t214im")
        g = color.rgb2gray(load_sample_image(nome)[::2, ::2].astype(float) / 255)
        orb = feature.ORB(n_keypoints=n, fast_threshold=0.05); orb.detect_and_extract(g)
        fig, ax = ml.fig(7, 4.6); ax.imshow(g, cmap="gray"); ax.scatter(orb.keypoints[:, 1], orb.keypoints[:, 0], s=30, facecolors="none", edgecolors=ml.AMBAR, linewidths=1.2); ax.axis("off")
        ax.set_title(f"{len(orb.keypoints)} keypoints (cantos e pontos distintivos)")
        ml.mostrar(fig)
        st.caption(f"Cada ponto vem com um descritor de {orb.descriptors.shape[1]} bits para comparação entre imagens. Pontos tendem a cair em cantos, texturas e contornos — não em regiões lisas.")


LESSON = Lesson(
    id="ml-com-imagens", trilha="t2", num=14, parte="Parte 4 · Dados não estruturados",
    titulo="Machine learning com imagens: features clássicas × Deep Learning",
    ideia="Antes das CNNs, extraía-se características à mão (HOG, ORB) e usava-se modelos clássicos. Quando ainda vale?",
    duracao="22 min", cards=CARDS, lab=lab, lab_titulo="Laboratório",
    estados_teste=[{"t214u": 8, "t214pp": 6}, {"t214u": 8, "t214pp": 4, "t214cc": 1}, {"t214u": 24, "t214pp": 6, "t214cc": 2}],
    lab_objetivo='Três abas, com imagens de **dígitos escritos à mão** (8×8 pixels).\n\n- **Aba 1:** veja como o HOG “enxerga” um dígito. *Dígito nº* escolhe a imagem. *pixels_per_cell* é o tamanho da célula, *cells_per_block* é quantas células formam um bloco e *orientations* é quantas faixas de ângulo o histograma tem.\n- **Aba 2:** o mesmo classificador (SVM) alimentado por pixels crus e por HOG. O teste é feito em imagens limpas e em imagens **deslocadas ±1 pixel**. *Ampliar para* muda o tamanho da imagem antes do HOG.\n- **Aba 3:** pontos-chave ORB em uma foto. *Nº máximo de keypoints* limita quantos pontos aparecem.',
    lab_observe='- **Aba 1:** os traços claros mostram a orientação dominante das bordas em cada célula. Células menores dão um vetor maior e mais detalhado. A conta do tamanho do vetor confere com o real.\n- **Aba 2:** na configuração padrão, o HOG **empata** com os pixels em imagens limpas e fica **muito mais robusto** ao deslocamento. Mas não é mágica: com células grandes demais em imagens minúsculas, ele **perde**, porque joga informação fora.\n- **Aba 3:** os pontos tendem a cair em cantos, texturas e contornos, e não em regiões lisas.',
    quiz=[
        Q("O HOG descreve uma imagem principalmente por…", ["Cores médias", "Histogramas da orientação das bordas, célula por célula", "Número de pixels", "Pontos-chave"], 1, "Capta a forma pela direção dos gradientes."),
        Q("Aumentar `pixels_per_cell` no HOG tende a…", ["Aumentar o vetor de características", "Diminuir o vetor e resumir formas mais gerais", "Não mudar nada", "Trocar o espaço de cor"], 1,
          "Menos células significa menos números."),
        Q("Quando o pipeline clássico (características + SVM) costuma ser preferível a uma CNN?", ["Com milhões de imagens variadas", "Com poucos dados, um problema simples e sem GPU", "Nunca", "Sempre"], 1,
          "É rápido, explicável e exige pouco dado."),
        Q("O que o ORB detecta?", ["Cores dominantes", "Pontos-chave (cantos e pontos distintivos) e suas descrições", "Texto", "Rostos"], 1, "São úteis para casar imagens."),
        Q("Por que padronizar as características antes do SVM?", ["Para o SVM usar GPU", "Porque ele é sensível à escala das colunas", "Para reduzir classes", "Não é necessário"], 1, "O SVM usa distâncias e produtos internos."),
    ],
    codigo='''
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from skimage.feature import hog
from skimage.transform import resize

# Imagens de dígitos 8x8 (valores de 0 a 16, que dividimos por 16) e suas respostas
dados = load_digits()
imgs, y = dados.images / 16.0, dados.target

# Duas representações: HOG (ampliando para 16x16) e pixels crus (64 colunas)
X_hog = np.array([hog(resize(i, (16, 16)), orientations=9, pixels_per_cell=(4, 4), cells_per_block=(2, 2)) for i in imgs])
X_pix = imgs.reshape(len(imgs), -1)

# Treina o mesmo SVM nas duas e compara a acurácia no teste
for nome, X in [("pixels", X_pix), ("HOG", X_hog)]:
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, stratify=y, test_size=0.3, random_state=0)
    m = make_pipeline(StandardScaler(), SVC()).fit(X_tr, y_tr)
    print(nome, X.shape[1], "colunas → acurácia:", round(m.score(X_te, y_te), 3))

# ORB no OpenCV:  orb = cv2.ORB_create(500); kp, desc = orb.detectAndCompute(cinza, None)
''',
)
