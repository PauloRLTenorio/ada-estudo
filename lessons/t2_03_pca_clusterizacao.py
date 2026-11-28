import numpy as np
import streamlit as st
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.datasets import load_digits, load_wine
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from core import ml
from core.lesson import Card, Lesson, Q

CARDS = [
    Card("Sem rótulos, sem professor",
         "Na Trilha 1 todo exemplo tinha uma resposta (`y`). No **aprendizado não supervisionado** só existe `X`: o objetivo não é prever, é **descobrir estrutura**. "
         "As duas grandes famílias desta parada são **clusterização** (achar grupos) e **redução de dimensionalidade** (resumir muitas variáveis em poucas)."),
    Card("Clusterização: achar grupos parecidos",
         "Agrupar exemplos de modo que os **do mesmo grupo se pareçam entre si** e **difiram dos outros grupos**. Três grandes abordagens:\n\n"
         "- **Particional** (ex.: **K-means**): você define o número de grupos.\n"
         "- **Por densidade** (ex.: **DBSCAN**): grupos são regiões densas, e o resto é ruído.\n"
         "- **Hierárquica** (ex.: **aglomerativa**): constrói uma árvore de fusões (dendrograma).\n\n"
         "Aplicações: segmentação de clientes, detecção de anomalias, compactação de imagens, organização de documentos, exploração de dados.", tipo="ideia"),
    Card("Desafios da clusterização",
         "- **Não há resposta certa** para conferir: a avaliação é indireta (coesão, separação, utilidade para o negócio).\n"
         "- **Quantos grupos?** Em muitos métodos isso precisa ser decidido.\n"
         "- **Escala e distância** definem o que é “parecido”: padronize.\n"
         "- **Formato dos grupos** (esféricos? alongados? aninhados?) varia, e cada algoritmo tem um viés.\n"
         "- **Alta dimensão** deixa as distâncias pouco informativas.", tipo="cuidado"),
    Card("PCA: olhar de onde há mais variação",
         "A **Análise de Componentes Principais** encontra novos eixos (os **componentes principais**), perpendiculares entre si, "
         "ordenados pela quantidade de **variância** que capturam. O 1º componente é a direção em que os dados mais se espalham; o 2º, a próxima, e assim por diante.\n\n"
         "Ficar só com os primeiros componentes resume os dados perdendo pouca informação: bom para **visualizar**, **comprimir** e **reduzir ruído**.",
         destaque="PCA exige variáveis padronizadas: senão, a de maior escala vira o ‘componente principal’."),
    Card("Quanto reter?",
         "Cada componente tem uma **variância explicada** (fração da variação total). Soma-se de forma acumulada e escolhe-se o menor número de componentes que passe de um alvo (por exemplo, 90–95%). "
         "Um gráfico de **cotovelo** (scree plot) ajuda a ver onde o ganho de cada componente novo fica pequeno.", tipo="dica"),
    Card("Seleção × extração de variáveis",
         "**Selecionar** variáveis é escolher um subconjunto das originais (mantém o significado; ex.: Lasso). "
         "**Extrair** (PCA) cria **novas variáveis combinadas**, mais compactas mas **menos interpretáveis**. "
         "Vantagens do PCA: menos dimensões, menos redundância, mais rapidez. Desvantagem: os componentes não têm um significado direto de negócio.",
         tipo="ideia"),
]


@st.cache_data(show_spinner=False)
def _pca_vinhos():
    d = load_wine(); Z = StandardScaler().fit_transform(d.data)
    p = PCA().fit(Z)
    return d, Z, p


@st.cache_data(show_spinner=False)
def _digitos():
    d = load_digits(); return d.data, d.target


def lab():
    t1, t2, t3 = st.tabs(["🍷 PCA nos vinhos", "🔢 Comprimir dígitos", "🔍 Um mesmo dado, três algoritmos"])
    with t1:
        d, Z, p = _pca_vinhos()
        padron = st.toggle("Padronizar antes (recomendado)", value=True, key="t203pad")
        if padron:
            Zm = Z; pm = p
        else:
            Zm = d.data; pm = PCA().fit(d.data)
        proj = pm.transform(Zm)
        f, (ax1, ax2) = ml.plt.subplots(1, 2, figsize=(10.5, 4))
        for c in range(3):
            ax1.scatter(proj[d.target == c, 0], proj[d.target == c, 1], s=22, color=ml.CLASSES[c], edgecolor="white", label=d.target_names[c])
        ax1.set_xlabel(f"PC1 ({pm.explained_variance_ratio_[0]:.0%})"); ax1.set_ylabel(f"PC2 ({pm.explained_variance_ratio_[1]:.0%})")
        ax1.legend(); ax1.set_title("13 variáveis → 2 componentes")
        ev = pm.explained_variance_ratio_
        ax2.bar(range(1, 14), ev, color=ml.VERDE, alpha=.8, label="por componente"); ax2.plot(range(1, 14), np.cumsum(ev), color=ml.AMBAR, lw=2.4, marker="o", label="acumulada")
        ax2.axhline(.9, color=ml.CINZA, ls="--"); ax2.set_xlabel("componente"); ax2.set_ylabel("variância explicada"); ax2.legend(); ax2.set_title("Quanto cada componente explica")
        ml.mostrar(f)
        n90 = int(np.searchsorted(np.cumsum(ev), .9) + 1)
        st.metric("Componentes para 90% da variância", n90)
        st.caption("Sem padronizar, a variável `proline` (valores na casa das centenas) engole tudo: um componente explica quase 100% e as classes ficam coladas. "
                   "Padronizado, 2 componentes já separam bem os três tipos de vinho.")
    with t2:
        X, y = _digitos()
        k = st.slider("Componentes mantidos", 1, 64, 10, key="t203k")
        p = PCA(k).fit(X); rec = p.inverse_transform(p.transform(X))
        idx = [0, 1, 2, 3, 4, 5, 6, 7]
        f, axs = ml.plt.subplots(2, 8, figsize=(10.5, 3))
        for j, i in enumerate(idx):
            axs[0, j].imshow(X[i].reshape(8, 8), cmap="gray_r"); axs[1, j].imshow(rec[i].reshape(8, 8), cmap="gray_r")
            axs[0, j].axis("off"); axs[1, j].axis("off")
        axs[0, 0].set_title("original", loc="left", fontsize=9); axs[1, 0].set_title("reconstruído", loc="left", fontsize=9)
        ml.mostrar(f)
        c1, c2 = st.columns(2)
        c1.metric("Variância mantida", f"{p.explained_variance_ratio_.sum():.0%}"); c2.metric("Compressão", f"64 → {k} números por imagem")
        st.caption("Com 10 componentes já se reconhecem os dígitos usando ~15% dos números originais. É PCA como compressão.")
    with t3:
        nome = st.selectbox("Formato dos dados", ["Blocos", "Luas", "Círculos"], key="t203f")
        X, _ = ml.dados2d(nome, 300, .15)
        Xs = StandardScaler().fit_transform(X)
        algs = [("K-means (k=2)", KMeans(2, n_init=10, random_state=0).fit_predict(Xs)),
                ("DBSCAN", DBSCAN(eps=.3, min_samples=5).fit_predict(Xs)),
                ("Hierárquico (single)", AgglomerativeClustering(2, linkage="single").fit_predict(Xs))]
        f, axs = ml.plt.subplots(1, 3, figsize=(11, 3.6))
        for ax, (n_, lab_) in zip(axs, algs):
            cor = [("#1d2b2a" if l < 0 else ml.CLASSES[l % 4]) for l in lab_]
            ax.scatter(Xs[:, 0], Xs[:, 1], c=cor, s=18, edgecolor="white", linewidth=.4); ax.set_title(n_); ax.grid(False)
        ml.mostrar(f)
        st.caption("Cada algoritmo tem um **viés** sobre o que é um grupo. Em “Luas” e “Círculos”, o K-means corta ao meio (grupos esféricos); "
                   "os de densidade/encadeamento seguem a forma. Pontos pretos no DBSCAN = ruído. As próximas paradas aprofundam cada um.")


LESSON = Lesson(
    id="pca-clusterizacao", trilha="t2", num=3, parte="Parte 2 · Aprendizado não supervisionado",
    titulo="Sem rótulos: clusterização e PCA",
    ideia="Descobrir grupos e resumir dimensões quando ninguém disse qual é a resposta certa.",
    duracao="18 min", cards=CARDS, lab=lab, lab_titulo="Laboratório",
    quiz=[
        Q("O que diferencia aprendizado não supervisionado do supervisionado?",
          ["Usa mais dados", "Não há variável alvo; busca-se estrutura nos dados", "Só serve para imagens", "Exige GPU"], 1, "Só existe X."),
        Q("O primeiro componente principal é…", ["A variável mais correlacionada com o alvo", "A direção de maior variância dos dados",
                                                 "A média das variáveis", "O cluster maior"], 1, "Os componentes são ordenados pela variância que capturam."),
        Q("Por que padronizar antes do PCA?", ["Para ter menos linhas", "Para que variáveis de grande escala não dominem a variância", "Para acelerar o plot", "Não é necessário"], 1,
          "O PCA maximiza variância; escalas diferentes distorcem os componentes."),
        Q("Qual afirmação sobre PCA é verdadeira?", ["Mantém o significado original das variáveis", "Cria combinações das variáveis, menos interpretáveis", "Precisa dos rótulos", "Aumenta a dimensão"], 1,
          "É extração de variáveis, não seleção."),
    ],
    codigo='''
from sklearn.datasets import load_wine
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import numpy as np

X, y = load_wine(return_X_y=True)
pca = make_pipeline(StandardScaler(), PCA(n_components=0.90))   # reter 90% da variância
Z = pca.fit_transform(X)
print("dimensões:", X.shape[1], "→", Z.shape[1])
print("variância explicada acumulada:", np.cumsum(pca[-1].explained_variance_ratio_).round(3))
''',
)
