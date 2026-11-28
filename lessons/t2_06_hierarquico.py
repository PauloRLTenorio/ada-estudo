import numpy as np
import streamlit as st
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
from sklearn.cluster import AgglomerativeClustering
from sklearn.preprocessing import StandardScaler

from core import ml
from core.lesson import Card, Lesson, Q

CARDS = [
    Card("Uma árvore de agrupamentos",
         "Na **clusterização hierárquica** não se escolhe K de início. Constrói-se uma **hierarquia**: dos grupos pequenos aos grandes, "
         "como uma árvore genealógica dos dados. Depois você “corta” a árvore na altura que quiser para obter K grupos."),
    Card("Aglomerativa (de baixo para cima)",
         "É a versão mais usada:\n\n1. Comece com **cada ponto como um grupo**.\n"
         "2. Ache os **dois grupos mais próximos** e junte-os.\n3. Repita até sobrar **um único grupo**.\n\n"
         "A versão **divisiva** faz o caminho inverso (de cima para baixo), mas é bem menos comum.", destaque="Cada fusão é registrada, e a história inteira vira o dendrograma."),
    Card("Distância entre pontos",
         "Primeiro é preciso medir a distância entre dois **pontos**: **euclidiana** (a padrão), **Manhattan**, **cosseno**, etc. "
         "A escolha depende dos dados — e, como sempre, **padronize** as variáveis antes."),
    Card("Critério de ligação (linkage)",
         "Mas como medir a distância entre dois **grupos**? É o *linkage*:\n\n"
         "- **Single**: a menor distância entre quaisquer dois pontos dos grupos. Segue cadeias e formas alongadas, mas pode “encadear” grupos distintos.\n"
         "- **Complete**: a maior distância entre pontos. Gera grupos compactos e de tamanho parecido.\n"
         "- **Average**: a média de todas as distâncias entre pares. Meio-termo.\n"
         "- **Ward**: junta os grupos cuja fusão **menos aumenta a variância** interna. Costuma dar grupos equilibrados — ótimo padrão para dados em nuvens.", tipo="formula"),
    Card("Lendo um dendrograma",
         "O eixo horizontal são os exemplos; o **vertical é a distância** em que cada fusão acontece. Uma linha horizontal alta significa que dois grupos muito distantes foram forçados a se unir. "
         "**Cortar** com uma linha horizontal em certa altura define os grupos: conte quantas linhas verticais ela cruza. "
         "Um bom corte costuma ficar logo antes de um **grande salto** de altura.", tipo="dica"),
    Card("Prós e contras",
         "**Prós**: não exige K de antemão, o dendrograma mostra a estrutura em vários níveis, funciona com várias distâncias.\n"
         "**Contras**: custo cerca de $O(n^2)$ em memória/tempo (inviável para centenas de milhares de pontos), **decisões irreversíveis** (uma fusão ruim não é desfeita) e sensível a ruído e ao linkage escolhido.",
         tipo="cuidado"),
]


def lab():
    t1, t2 = st.tabs(["🌿 Dendrograma e corte", "🔗 Comparar linkages"])
    with t1:
        a, b, c = st.columns(3)
        ds = a.selectbox("Dados", ["Blocos", "Luas", "Círculos"], key="t206d")
        lk = b.selectbox("Linkage", ["ward", "complete", "average", "single"], key="t206l")
        k = c.slider("Nº de grupos (corte)", 2, 8, 3, key="t206k")
        if ds == "Blocos":
            from sklearn.datasets import make_blobs
            X, _ = make_blobs(60, centers=3, cluster_std=.9, random_state=3)
        else:
            X, _ = ml.dados2d(ds, 60, .08)
        Xs = StandardScaler().fit_transform(X)
        Z = linkage(Xs, method=lk); lab_ = fcluster(Z, k, criterion="maxclust")
        altura = (Z[-k, 2] + Z[-k + 1, 2]) / 2 if k > 1 else Z[-1, 2]
        f, (ax1, ax2) = ml.plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1, 1.4]})
        ax1.scatter(Xs[:, 0], Xs[:, 1], c=[ml.CLASSES[(l - 1) % 4] for l in lab_], s=40, edgecolor="white"); ax1.set_title(f"{k} grupos"); ax1.grid(False)
        dendrogram(Z, ax=ax2, no_labels=True, color_threshold=0, above_threshold_color="#6b7570")
        ax2.axhline(altura, color=ml.AMBAR, lw=2.4, label="corte"); ax2.legend(); ax2.set_ylabel("distância da fusão"); ax2.set_title("Dendrograma"); ax2.grid(False)
        ml.mostrar(f)
        st.caption("Arraste o número de grupos: a linha laranja sobe/desce no dendrograma. Os melhores cortes ficam **antes de saltos grandes** de altura. "
                   "Em Luas/Círculos, troque para `single`.")
    with t2:
        ds = st.selectbox("Dados", ["Luas", "Círculos", "Blocos"], key="t206d2")
        X, _ = ml.dados2d(ds, 250, .1); Xs = StandardScaler().fit_transform(X)
        f, axs = ml.plt.subplots(1, 4, figsize=(12.5, 3.3))
        for ax, lk in zip(axs, ["ward", "complete", "average", "single"]):
            lab_ = AgglomerativeClustering(2, linkage=lk).fit_predict(Xs)
            ax.scatter(Xs[:, 0], Xs[:, 1], c=[ml.CLASSES[l] for l in lab_], s=14, edgecolor="white", linewidth=.3); ax.set_title(lk); ax.grid(False)
        ml.mostrar(f)
        st.caption("`single` segue a forma (aqui acerta Luas e Círculos, mas é frágil com ruído); `ward`, `complete` e `average` preferem grupos compactos e falham em Círculos.")


LESSON = Lesson(
    id="hierarquico", trilha="t2", num=6, parte="Parte 2 · Aprendizado não supervisionado",
    titulo="Agrupamento hierárquico e dendrogramas",
    ideia="Em vez de escolher K antes, construa a árvore completa de fusões e corte onde fizer sentido.",
    duracao="16 min", cards=CARDS, lab=lab, lab_titulo="Laboratório",
    quiz=[
        Q("Na clusterização aglomerativa, o algoritmo começa com…", ["Um grupo só", "Cada ponto como um grupo", "K centroides aleatórios", "Os outliers"], 1, "Depois vai fundindo os mais próximos."),
        Q("O critério ‘single’ mede a distância entre grupos como…", ["A máxima entre pontos", "A mínima entre quaisquer dois pontos dos grupos", "A média", "A variância"], 1,
          "Por isso encadeia pontos próximos e segue formas alongadas."),
        Q("No dendrograma, o eixo vertical representa…", ["O número de pontos", "A distância (dissimilaridade) em que os grupos foram fundidos", "A silhueta", "O tempo de execução"], 1, "Saltos grandes indicam fusões entre grupos muito distantes."),
        Q("Uma limitação da clusterização hierárquica é…", ["Exigir rótulos", "Custo alto com muitos pontos e fusões irreversíveis", "Só funcionar com 2 grupos", "Não aceitar dados numéricos"], 1, "O custo é ~O(n²) e fusões não são desfeitas."),
    ],
    codigo='''
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
from sklearn.cluster import AgglomerativeClustering
from sklearn.datasets import make_blobs
from sklearn.preprocessing import StandardScaler

X, _ = make_blobs(80, centers=3, cluster_std=0.9, random_state=3)
X = StandardScaler().fit_transform(X)

Z = linkage(X, method="ward")                 # histórico de fusões
dendrogram(Z, no_labels=True); plt.show()      # veja os saltos de altura
rotulos = fcluster(Z, t=3, criterion="maxclust")

# mesma coisa via scikit-learn
m = AgglomerativeClustering(n_clusters=3, linkage="ward").fit(X)
print(rotulos[:10], m.labels_[:10])
''',
)
