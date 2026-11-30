import numpy as np
import streamlit as st
from sklearn.cluster import DBSCAN
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from core import ml
from core.lesson import Card, Lesson, Q

CARDS = [
    Card("Grupos são regiões densas",
         "O **DBSCAN** enxerga um grupo como uma **região densa de pontos** (cheia de pontos juntos), separada das outras por regiões vazias. "
         "O nome é *Density-Based Spatial Clustering of Applications with Noise* (agrupamento por densidade, com ruído).\n\n"
         "Duas vantagens sobre o K-means: você **não precisa dizer quantos grupos existem**, e ele **identifica ruído** (pontos isolados que não pertencem a grupo nenhum).",
         destaque="Onde há muitos pontos juntos, há um grupo. Pontos isolados são ruído."),
    Card("Dois hiperparâmetros",
         "- **ε (eps):** o **raio** da vizinhança de um ponto (até onde olhar ao redor).\n"
         "- **MinPts** (`min_samples`): quantos pontos, contando o próprio, precisam existir dentro do raio ε para a região ser considerada densa.\n\n"
         "Com esses dois números, cada ponto vira de um de três tipos."),
    Card("Pontos centrais, de borda e ruído",
         "- **Ponto central (core):** tem **pelo menos MinPts** pontos dentro de ε. É o miolo do grupo.\n"
         "- **Ponto de borda:** não tem vizinhos suficientes, mas está **dentro do raio de um ponto central**. Faz parte do grupo, mas não o sustenta.\n"
         "- **Ruído (outlier):** não é nem central nem de borda.\n\n"
         "Um grupo é formado por pontos centrais **ligados entre si** (um alcança o outro por uma cadeia de vizinhanças) mais as suas bordas.",
         destaque="No scikit-learn, o ruído recebe o rótulo −1."),
    Card("O algoritmo",
         "1. Escolha um ponto ainda não visitado e conte os vizinhos em ε.\n"
         "2. Se tiver MinPts ou mais, **começa um grupo**. Em cadeia, vai incluindo os vizinhos, e os vizinhos dos vizinhos que também sejam centrais.\n"
         "3. Se não, marca como ruído (ele pode virar borda de outro grupo depois).\n"
         "4. Repete até visitar todos os pontos.", tipo="ideia"),
    Card("Como escolher ε e MinPts",
         "- **MinPts:** regra prática, pelo menos o **número de colunas + 1**. Comum usar **2 × colunas** (ou 4 a 5 em duas colunas). Mais ruído nos dados pede MinPts maior.\n"
         "- **ε:** use o **gráfico de k-distância**. Para cada ponto, calcule a distância até o seu k-ésimo vizinho (k = MinPts), ordene do menor para o maior e procure o **“joelho”** da curva. "
         "Antes do joelho estão os pontos densos, e depois dele, o ruído.", tipo="dica"),
    Card("Prós e contras",
         "**Prós:** acha grupos de **qualquer formato**, detecta ruído, não exige K.\n"
         "**Contras:** um único ε não serve para grupos com **densidades muito diferentes**, é sensível à escolha de ε e sofre com muitas colunas. "
         "Padronize os dados antes. Variações como **HDBSCAN** e **OPTICS** lidam com densidades variáveis.", tipo="cuidado"),
]


def lab():
    a, b, c, d = st.columns(4)
    ds = a.selectbox("Dados", ["Luas", "Círculos", "Blocos"], key="t205d", help="Luas: duas meias-luas. Círculos: um anel em volta de um monte. Blocos: dois montes.")
    ruido = b.slider("Ruído", 0.02, 0.35, 0.1, 0.01, key="t205r", help="O quanto os pontos se espalham.")
    eps = c.slider("ε (raio)", 0.05, 1.0, 0.3, 0.01, key="t205e", help="Até onde cada ponto olha ao redor.")
    ms = d.slider("MinPts", 2, 20, 5, key="t205m", help="Quantos pontos juntos formam uma região densa.")
    out = st.checkbox("Adicionar 25 pontos de ruído espalhados", value=True, key="t205o", help="Acrescenta pontos soltos ao acaso.")
    X, _ = ml.dados2d(ds, 320, ruido)
    if out:
        r = np.random.default_rng(0)
        X = np.vstack([X, r.uniform(X.min(0) - .5, X.max(0) + .5, (25, 2))])
    Xs = StandardScaler().fit_transform(X)
    m = DBSCAN(eps=eps, min_samples=ms).fit(Xs)
    lab_ = m.labels_; nclu = len(set(lab_)) - (1 if -1 in lab_ else 0); ruido_n = int((lab_ == -1).sum())
    central = np.zeros(len(Xs), bool); central[m.core_sample_indices_] = True

    f, (ax1, ax2) = ml.plt.subplots(1, 2, figsize=(10.8, 4.2))
    for j in sorted(set(lab_)):
        msk = lab_ == j
        if j == -1:
            ax1.scatter(Xs[msk, 0], Xs[msk, 1], marker="x", s=36, color="#1d2b2a", label="ruído")
        else:
            ax1.scatter(Xs[msk & central, 0], Xs[msk & central, 1], s=30, color=ml.CLASSES[j % 4], edgecolor="white")
            ax1.scatter(Xs[msk & ~central, 0], Xs[msk & ~central, 1], s=14, color=ml.CLASSES[j % 4], alpha=.55)
    ax1.set_title(f"{nclu} grupo(s) · {ruido_n} ruído(s) (grande = central, pequeno = borda)"); ax1.grid(False)
    if ruido_n: ax1.legend(loc="upper right")
    kd = np.sort(NearestNeighbors(n_neighbors=ms).fit(Xs).kneighbors(Xs)[0][:, -1])
    ax2.plot(kd, color=ml.VERDE, lw=2.4); ax2.axhline(eps, color=ml.AMBAR, lw=2, label=f"ε = {eps:.2f}")
    ax2.set_xlabel("pontos ordenados"); ax2.set_ylabel(f"distância ao {ms}º vizinho"); ax2.set_title("Gráfico de k-distância (procure o joelho)"); ax2.legend()
    ml.mostrar(f)
    k1, k2, k3 = st.columns(3)
    k1.metric("Grupos encontrados", nclu); k2.metric("Pontos de ruído", ruido_n); k3.metric("Pontos centrais", int(central.sum()))
    if nclu <= 1 and ruido_n < 20:
        st.info("ε grande demais: tudo virou **um só grupo**. Diminua ε.")
    elif ruido_n > len(Xs) * .5:
        st.warning("ε pequeno demais (ou MinPts alto): mais da metade dos pontos virou **ruído**. Aumente ε.")
    st.caption("Em “Luas” e “Círculos” o DBSCAN acerta a forma onde o K-means falhou. Procure o ε no joelho do gráfico ao lado; "
               "ε fora do joelho gera um grupo gigante (alto) ou ruído demais (baixo).")


LESSON = Lesson(
    id="dbscan", trilha="t2", num=5, parte="Parte 2 · Aprendizado não supervisionado",
    titulo="DBSCAN: agrupar por densidade",
    ideia="Grupos de qualquer formato, e o que fica de fora é ruído — sem precisar dizer quantos grupos existem.",
    duracao="16 min", cards=CARDS, lab=lab, lab_titulo="Laboratório",
    lab_objetivo='Os dados são simulados. O DBSCAN procura as regiões densas.\n\n- **Dados:** *Luas* (duas meias-luas), *Círculos* (um anel em volta de um monte) ou *Blocos* (dois montes). *Ruído* é o quanto os pontos se espalham.\n- **ε (raio):** até onde cada ponto olha ao redor. **MinPts:** quantos pontos juntos formam uma região densa.\n- A caixa de baixo acrescenta 25 pontos espalhados ao acaso, que o DBSCAN deve tratar como ruído.',
    lab_observe='- **Gráfico da esquerda:** cada cor é um grupo. Os **X pretos** são ruído. Os pontos grandes são centrais, e os pequenos são de borda.\n- **Gráfico da direita:** a distância ao k-ésimo vizinho de cada ponto, em ordem. A linha laranja é o ε. O melhor ε fica perto do “joelho” da curva.\n- ε alto demais: tudo vira **um só grupo**. ε baixo demais: a maioria dos pontos vira **ruído**. Nas *Luas* e nos *Círculos*, o DBSCAN acerta a forma onde o K-means falhou.',
    quiz=[
        Q("Um ponto de borda no DBSCAN é aquele que…",
          ["Tem pelo menos MinPts vizinhos em ε", "Está no raio de um ponto central, mas não tem vizinhos suficientes", "Não tem nenhum vizinho", "É o centro do grupo"], 1, "Ele pertence ao grupo, mas não o sustenta."),
        Q("Se o ε é muito grande, o que tende a ocorrer?", ["Muito ruído", "Tudo vira um grande grupo", "Mais grupos", "Nada"], 1, "Os raios se sobrepõem a ponto de conectar todas as regiões."),
        Q("Para que serve o gráfico de k-distância?", ["Escolher o K do K-means", "Sugerir o ε (o “joelho”)", "Medir a acurácia", "Reduzir dimensão"], 1, "O joelho separa os pontos densos do ruído."),
        Q("Uma vantagem do DBSCAN sobre o K-means é…", ["Ser sempre mais rápido", "Achar formas quaisquer e identificar ruído sem precisar do K", "Funcionar com densidades muito diferentes", "Ser supervisionado"], 1,
          "Mas um ε único ainda falha quando as densidades são muito diferentes."),
    ],
    codigo='''
import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.datasets import make_moons
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

# Dados de exemplo: duas meias-luas, padronizadas
X, _ = make_moons(400, noise=0.08, random_state=0)
X = StandardScaler().fit_transform(X)

# 1) Sugerir o eps pelo gráfico de k-distância (k = min_samples)
min_samples = 5
d, _ = NearestNeighbors(n_neighbors=min_samples).fit(X).kneighbors(X)
kdist = np.sort(d[:, -1])       # desenhe esta lista e procure o "joelho"

# 2) Rodar o DBSCAN com o eps escolhido
m = DBSCAN(eps=0.25, min_samples=min_samples).fit(X)
print("grupos:", len(set(m.labels_)) - (1 if -1 in m.labels_ else 0), "ruído:", (m.labels_ == -1).sum())   # -1 = ruído
''',
)
