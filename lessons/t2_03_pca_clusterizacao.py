import numpy as np
import streamlit as st
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.datasets import load_digits, load_wine
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from core import ml
from core.lesson import Card, Lesson, Q

CARDS = [
    Card("Sem respostas, sem professor",
         "Na Trilha 1, todo exemplo vinha com uma resposta (`y`). No **aprendizado não supervisionado** só existe `X`: o objetivo não é prever, é **descobrir estrutura**. "
         "Esta parada tem as duas grandes famílias:\n\n"
         "- **Clusterização:** achar **grupos** de exemplos parecidos.\n"
         "- **Redução de dimensionalidade:** **resumir** muitas colunas em poucas.",
         destaque="Sem resposta para conferir, o modelo só procura padrões."),
    Card("Clusterização: achar grupos parecidos",
         "Agrupar os exemplos de modo que os **do mesmo grupo se pareçam entre si** e **difiram dos outros grupos**. Três abordagens principais:\n\n"
         "- **Particional**, como o **K-means** (parada 4): você diz quantos grupos quer.\n"
         "- **Por densidade**, como o **DBSCAN** (parada 5): grupos são regiões cheias de pontos, e o resto é ruído.\n"
         "- **Hierárquica** (parada 6): constrói uma árvore de fusões, o dendrograma.\n\n"
         "Usos: segmentar clientes, achar comportamentos fora do padrão, compactar imagens, organizar documentos, explorar dados novos.", tipo="ideia"),
    Card("Desafios da clusterização",
         "- **Não há resposta certa** para conferir. A avaliação é indireta (os grupos são coesos? Ajudam o negócio?).\n"
         "- **Quantos grupos?** Em muitos métodos você precisa decidir.\n"
         "- **Escala e distância** definem o que é “parecido”: padronize.\n"
         "- **O formato dos grupos** varia (redondos? alongados? um dentro do outro?), e cada algoritmo tem uma preferência.\n"
         "- **Muitas colunas** deixam as distâncias pouco informativas.", tipo="cuidado"),
    Card("PCA: olhar de onde há mais variação",
         "**Variância** é o quanto os valores se espalham. A **Análise de Componentes Principais** (PCA) encontra **novos eixos**, chamados de **componentes principais**, "
         "perpendiculares entre si e ordenados pela quantidade de variância que capturam.\n\n"
         "Pense em fotografar um objeto 3D: há ângulos que mostram muito dele e ângulos que mostram pouco. O 1º componente é o “melhor ângulo” (onde os dados mais se espalham); o 2º é o melhor ângulo seguinte, e assim por diante.\n\n"
         "Ficar só com os primeiros componentes resume os dados perdendo pouca informação. Serve para **visualizar**, **comprimir** e **reduzir ruído**.",
         destaque="PCA exige colunas padronizadas: senão, a de maior escala vira o “componente principal”."),
    Card("Quantos componentes manter?",
         "Cada componente tem uma **variância explicada**: a fração da variação total que ele captura. Soma-se de forma **acumulada**, e escolhe-se o menor número de componentes que passe de um alvo "
         "(por exemplo, 90% ou 95%). O gráfico de **cotovelo** ajuda a ver onde o ganho de cada componente novo fica pequeno.", tipo="dica"),
    Card("Selecionar × extrair colunas",
         "**Selecionar** colunas é escolher um subconjunto das originais, e elas mantêm o significado (como o Lasso fazia). "
         "**Extrair** (PCA) cria **colunas novas, combinadas**: mais compactas, mas **menos fáceis de interpretar**. "
         "Vantagens do PCA: menos dimensões, menos redundância e mais rapidez. Desvantagem: um componente não tem um significado direto de negócio.",
         tipo="ideia"),
    Card("Imagens também são números",
         "No laboratório você vai comprimir imagens de **dígitos escritos à mão**. Cada imagem tem 8 × 8 = 64 **pixels** (pontinhos), e cada pixel é um número de cinza. "
         "Ou seja, cada imagem é uma linha de uma tabela com 64 colunas. O PCA resume essas 64 colunas em poucas e depois **reconstrói** a imagem para você ver quanto sobrou.",
         tipo="dica"),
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
        padron = st.toggle("Padronizar antes (recomendado)", value=True, key="t203pad", help="Põe as 13 medidas na mesma régua antes do PCA.")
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
        k = st.slider("Componentes mantidos", 1, 64, 10, key="t203k", help="Quantos componentes o PCA guarda. Mais componentes = imagem mais fiel.")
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
        nome = st.selectbox("Formato dos dados", ["Blocos", "Luas", "Círculos"], key="t203f", help="Blocos: dois montes. Luas: duas meias-luas. Círculos: um anel em volta de um monte.")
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
    lab_objetivo='Três abas.\n\n- **Aba 1:** dados reais de **178 vinhos**, de 3 tipos, com 13 medidas químicas cada. O PCA resume as 13 colunas em 2 componentes. Ligue ou desligue *Padronizar antes*.\n- **Aba 2:** imagens de dígitos. *Componentes mantidos* diz quantos componentes o PCA guarda (de 64 possíveis).\n- **Aba 3:** três algoritmos de clusterização nos mesmos pontos. O K-means vem na parada 4; os outros dois, nas paradas 5 e 6. Por enquanto, só compare as formas.',
    lab_observe='- **Aba 1:** padronizado, 2 componentes já separam bem os três tipos de vinho. Sem padronizar, uma coluna (*proline*, de valores grandes) engole tudo, e as classes ficam coladas.\n- **Aba 2:** com poucos componentes a imagem fica borrada. Com ~10, os dígitos já são reconhecíveis, usando só ~15% dos números originais.\n- **Aba 3:** em *Luas* e *Círculos*, o K-means corta no meio (ele só faz grupos redondos), enquanto os outros seguem a forma. Pontos pretos no DBSCAN são “ruído”.',
    quiz=[
        Q("O que diferencia o aprendizado não supervisionado do supervisionado?",
          ["Usa mais dados", "Não há variável alvo; busca-se estrutura nos dados", "Só serve para imagens", "Exige GPU"], 1, "Só existe X."),
        Q("O primeiro componente principal é…", ["A coluna mais ligada à resposta", "A direção em que os dados mais se espalham (maior variância)",
                                                 "A média das colunas", "O maior grupo"], 1, "Os componentes são ordenados pela variância que capturam."),
        Q("Por que padronizar antes do PCA?", ["Para ter menos linhas", "Para que colunas de grande escala não dominem a variância", "Para acelerar o gráfico", "Não é necessário"], 1,
          "O PCA maximiza a variância, e escalas diferentes distorcem os componentes."),
        Q("Qual afirmação sobre o PCA é verdadeira?", ["Mantém o significado original das colunas", "Cria combinações das colunas, menos fáceis de interpretar", "Precisa das respostas", "Aumenta a dimensão"], 1,
          "É extração de colunas, não seleção."),
    ],
    codigo='''
from sklearn.datasets import load_wine
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import numpy as np

# Dados reais: 178 vinhos, 13 medidas químicas cada
X, y = load_wine(return_X_y=True)

# Padroniza e depois aplica o PCA, mantendo componentes suficientes para explicar 90% da variância
pca = make_pipeline(StandardScaler(), PCA(n_components=0.90))
Z = pca.fit_transform(X)
print("colunas:", X.shape[1], "→", Z.shape[1])
print("variância explicada acumulada:", np.cumsum(pca[-1].explained_variance_ratio_).round(3))
''',
)
