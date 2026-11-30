import numpy as np
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs
from sklearn.metrics import silhouette_samples, silhouette_score

from core import ml
from core.lesson import Card, Lesson, Q

CARDS = [
    Card("A ideia",
         "O **K-means** divide os dados em **K grupos** (o K é um número que você escolhe). Cada grupo é representado por um **centroide**, o ponto médio dele. "
         "Cada exemplo pertence ao grupo do centroide **mais próximo**.\n\n"
         "É simples, rápido e o algoritmo de clusterização mais usado.",
         destaque="Centroide = o “centro” de um grupo."),
    Card("O algoritmo em 4 passos",
         "1. **Inicialize:** coloque K centroides (sorteados, ou com o *k-means++*, que os espalha bem).\n"
         "2. **Atribua:** cada ponto vai para o centroide mais próximo.\n"
         "3. **Atualize:** cada centroide vai para a média dos seus pontos.\n"
         "4. **Repita** 2 e 3 até os centroides pararem de mudar.\n\n"
         "A cada rodada o erro nunca aumenta, mas o algoritmo pode parar num **ótimo local** (uma solução boa, não a melhor). Por isso se roda várias inicializações (`n_init`).",
         destaque="K-means: atribuir, recalcular, repetir."),
    Card("O que ele minimiza: a inércia",
         "A **inércia** é a soma das distâncias ao quadrado de cada ponto ao seu centroide (por isso também se chama WCSS):\n\n"
         "$$\\text{inércia}=\\sum_{k=1}^{K}\\sum_{x\\in C_k}\\lVert x-\\mu_k\\rVert^2$$\n\n"
         "Quanto menor, mais compactos os grupos. Mas atenção: a inércia **sempre diminui** quando o K cresce (com um grupo para cada ponto, ela é zero). "
         "Então não dá para escolher o K olhando só para ela.", tipo="formula"),
    Card("Escolhendo o K: o cotovelo",
         "Rode o K-means para K = 1, 2, 3… e desenhe a inércia. A curva cai rápido no começo e depois “achata”. O **cotovelo**, ponto em que o ganho de acrescentar um grupo passa a ser pequeno, sugere o K. "
         "Às vezes o cotovelo é suave e a escolha fica subjetiva.", tipo="dica"),
    Card("Escolhendo o K: a silhueta",
         "Para cada ponto, a **silhueta** compara a coesão $a$ (a distância média aos pontos do seu grupo) com a separação $b$ (a distância média ao grupo vizinho mais próximo):\n\n"
         "$$s=\\frac{b-a}{\\max(a,b)}\\in[-1,1]$$\n\n"
         "Perto de **1**: bem encaixado. Perto de **0**: na fronteira entre dois grupos. **Negativo**: provavelmente no grupo errado. "
         "A silhueta média para cada K é um critério mais objetivo que o cotovelo: escolha o K com a maior.", tipo="formula"),
    Card("Limitações",
         "O K-means assume grupos **redondos e de tamanho parecido**. Ele falha com formatos alongados ou um dentro do outro (luas, círculos), "
         "é **sensível a outliers** (que arrastam centroides) e à **escala** (padronize), e exige escolher o K de antemão. "
         "Para formas irregulares, use DBSCAN ou o hierárquico (próximas paradas).", tipo="cuidado"),
]


def _kmeans_manual(X, k, seed, max_it=12):
    r = np.random.default_rng(seed)
    cent = X[r.choice(len(X), k, replace=False)].copy(); hist = [(cent.copy(), None)]
    for _ in range(max_it):
        d = np.linalg.norm(X[:, None] - cent[None], axis=2); lab_ = d.argmin(1)
        novo = np.array([X[lab_ == j].mean(0) if (lab_ == j).any() else cent[j] for j in range(k)])
        hist.append((novo.copy(), lab_.copy()))
        if np.allclose(novo, cent): break
        cent = novo
    return hist


def lab():
    t1, t2, t3 = st.tabs(["🎞️ Passo a passo", "📐 Cotovelo e silhueta", "⚠️ Onde o K-means falha"])
    with t1:
        a, b, c = st.columns(3)
        k = a.slider("K", 2, 6, 3, key="t204k", help="Quantos grupos o K-means procura."); seed = b.slider("Semente da inicialização", 0, 20, 3, key="t204s", help="Muda o sorteio dos centroides iniciais.")
        X, _ = make_blobs(280, centers=4, cluster_std=1.1, random_state=2)
        hist = _kmeans_manual(X, k, seed)
        it = c.slider("Iteração", 0, len(hist) - 1, 0, key="t204it", help="Avance uma rodada de cada vez (atribuir e atualizar).")
        cent, labs = hist[it]
        f, ax = ml.fig(6.6, 4.2)
        if labs is None:
            ax.scatter(X[:, 0], X[:, 1], s=18, color="#b9ad92")
        else:
            ax.scatter(X[:, 0], X[:, 1], s=18, c=[ml.CLASSES[l % 4] for l in labs], edgecolor="white", linewidth=.4)
        ax.scatter(*cent.T, marker="X", s=240, color="#1d2b2a", edgecolor="white", linewidth=1.4, zorder=5)
        if it > 0:
            ant = hist[it - 1][0]
            for j in range(k): ax.plot([ant[j, 0], cent[j, 0]], [ant[j, 1], cent[j, 1]], color="#1d2b2a", lw=1.2, ls=":")
        inert = 0 if labs is None else float(sum(((X[labs == j] - cent[j]) ** 2).sum() for j in range(k)))
        ax.set_title(f"Iteração {it} de {len(hist) - 1}" + ("" if labs is None else f" — inércia {inert:,.0f}".replace(",", "."))); ax.grid(False)
        ml.mostrar(f)
        st.caption("Iteração 0: centroides sorteados. Depois: cada ponto pega a cor do centroide mais próximo e os X andam para o centro do seu grupo. "
                   "Com K = 3, a maioria das sementes chega à mesma solução, mas as sementes **7 e 8** terminam num agrupamento pior (inércia maior): é o **ótimo local**.")
    with t2:
        a, b = st.columns(2)
        real = a.slider("Nº real de grupos nos dados", 2, 7, 4, key="t204real", help="Quantos grupos existem de verdade nos dados simulados."); dp = b.slider("Dispersão dos grupos", 0.5, 2.5, 1.0, 0.1, key="t204dp", help="O quanto cada grupo é espalhado. Alto: os grupos se misturam.")
        X, _ = make_blobs(400, centers=real, cluster_std=dp, random_state=5)
        ks = list(range(2, 11)); iner, sil = [], []
        for kk in ks:
            m = KMeans(kk, n_init=10, random_state=0).fit(X); iner.append(m.inertia_); sil.append(silhouette_score(X, m.labels_))
        melhor = ks[int(np.argmax(sil))]
        f, (ax1, ax2) = ml.plt.subplots(1, 2, figsize=(10.5, 3.8))
        ax1.plot(ks, iner, marker="o", color=ml.VERDE, lw=2.4); ax1.set_xlabel("K"); ax1.set_ylabel("inércia"); ax1.set_title("Cotovelo")
        ax2.plot(ks, sil, marker="o", color=ml.AMBAR, lw=2.4); ax2.axvline(melhor, color=ml.ROSA, ls="--"); ax2.set_xlabel("K"); ax2.set_ylabel("silhueta média"); ax2.set_title("Silhueta")
        ml.mostrar(f)
        st.metric("K sugerido pela silhueta", melhor, delta=f"real: {real}", delta_color="off")
        m = KMeans(melhor, n_init=10, random_state=0).fit(X); s = silhouette_samples(X, m.labels_)
        f, ax = ml.fig(7, 3.2); y0 = 0
        for j in range(melhor):
            v = np.sort(s[m.labels_ == j]); ax.fill_betweenx(np.arange(y0, y0 + len(v)), 0, v, color=ml.CLASSES[j % 4], alpha=.85); y0 += len(v) + 8
        ax.axvline(s.mean(), color="#1d2b2a", ls="--"); ax.set_xlabel("silhueta de cada ponto"); ax.set_yticks([]); ax.set_title("Diagrama de silhueta")
        ml.mostrar(f)
        st.caption("Aumente a dispersão: grupos se sobrepõem, o cotovelo some e a silhueta cai. Quando o K sugerido não bate com o real, é um recado sobre os dados — não só sobre o algoritmo.")
    with t3:
        caso = st.selectbox("Situação difícil", ["Luas entrelaçadas", "Círculos concêntricos", "Tamanhos muito diferentes", "Outlier distante"], key="t204c")
        r = np.random.default_rng(1)
        if caso == "Luas entrelaçadas":
            X, _ = ml.dados2d("Luas", 300, .08); k = 2
        elif caso == "Círculos concêntricos":
            X, _ = ml.dados2d("Círculos", 300, .08); k = 2
        elif caso == "Tamanhos muito diferentes":
            X = np.vstack([r.normal(0, 2.2, (320, 2)), r.normal([5.2, 0], .35, (30, 2))]); k = 2
        else:
            X = np.vstack([r.normal([-2, 0], .6, (150, 2)), r.normal([2, 0], .6, (150, 2)), [[14, 12]]]); k = 2
        m = KMeans(k, n_init=10, random_state=0).fit(X)
        f, ax = ml.fig(6.4, 4)
        ax.scatter(X[:, 0], X[:, 1], s=18, c=[ml.CLASSES[l] for l in m.labels_], edgecolor="white", linewidth=.4)
        ax.scatter(*m.cluster_centers_.T, marker="X", s=240, color="#1d2b2a", edgecolor="white"); ax.grid(False); ax.set_title(f"K-means com K={k}")
        ml.mostrar(f)
        st.caption({"Luas entrelaçadas": "O K-means corta por uma reta: não entende formas curvas.",
                    "Círculos concêntricos": "Os grupos não são ‘nuvens’ em torno de um centro; a divisão sai errada.",
                    "Tamanhos muito diferentes": "O grupo grande ‘rouba’ pontos do pequeno para equilibrar as distâncias.",
                    "Outlier distante": "Um único ponto longe arrasta um centroide e distorce a divisão."}[caso])


LESSON = Lesson(
    id="kmeans", trilha="t2", num=4, parte="Parte 2 · Aprendizado não supervisionado",
    titulo="K-means",
    ideia="Atribuir, recalcular, repetir: agrupar pelo centro mais próximo — e saber quando isso falha.",
    duracao="18 min", cards=CARDS, lab=lab, lab_titulo="Laboratório",
    lab_objetivo='Três abas.\n\n- **Aba 1:** veja o K-means passo a passo. *K* é o número de grupos, *Semente* muda o sorteio inicial dos centroides, *Iteração* avança uma rodada de cada vez.\n- **Aba 2:** escolha o K ideal. *Nº real de grupos* e *Dispersão* mudam os dados. O gráfico mostra o cotovelo e a silhueta.\n- **Aba 3:** situações difíceis para o K-means.',
    lab_observe='- **Aba 1:** na iteração 0, os centroides (os X) são sorteados. Depois cada ponto pega a cor do centroide mais próximo e os X andam para o centro do seu grupo. Dependendo da semente, o K-means pode parar numa solução pior (inércia maior): é o **ótimo local**.\n- **Aba 2:** aumente a dispersão: os grupos se misturam, o cotovelo some e a silhueta cai. Quando o K sugerido não bate com o real, é um recado sobre os dados.\n- **Aba 3:** o K-means corta por reta nas luas, falha nos círculos, rouba pontos do grupo pequeno e é arrastado por um outlier.',
    quiz=[
        Q("O que o K-means minimiza?", ["A distância entre centroides", "A soma das distâncias ao quadrado dos pontos ao seu centroide (inércia)", "O número de grupos", "A silhueta"], 1,
          "A inércia mede o quanto os grupos são compactos."),
        Q("Por que não se escolhe o K pelo menor valor de inércia?", ["Porque é lenta", "Porque a inércia sempre diminui quando o K aumenta", "Porque só funciona com K = 2", "Porque depende de respostas"], 1,
          "Com um grupo para cada ponto, a inércia é zero e não serve para nada."),
        Q("Uma silhueta próxima de 1 significa…", ["Ponto mal agrupado", "Ponto bem coeso com seu grupo e distante dos outros", "Ruído", "Outlier"], 1, "A silhueta é alta quando a distância ao próprio grupo é bem menor que ao vizinho."),
        Q("Em qual caso o K-means tende a falhar?", ["Grupos redondos e bem separados", "Grupos em formato de luas entrelaçadas", "Dados padronizados", "K pequeno"], 1,
          "Ele assume grupos redondos em torno de um centro."),
        Q("Qual é o 2º passo do K-means em cada rodada?", ["Atribuir cada ponto ao centroide mais próximo", "Apagar os centroides", "Sortear de novo os pontos", "Escolher o K"], 0,
          "O ciclo é: atribuir cada ponto ao centroide mais próximo e depois atualizar cada centroide para a média do seu grupo."),
    ],
    codigo='''
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

# Dados de exemplo: 4 grupos. Padronizamos antes (o K-means usa distâncias)
X, _ = make_blobs(400, centers=4, cluster_std=1.0, random_state=5)
X = StandardScaler().fit_transform(X)

# Testa K de 2 a 8 e mostra a inércia (queda) e a silhueta (maior = melhor)
for k in range(2, 9):
    m = KMeans(n_clusters=k, n_init=10, random_state=0).fit(X)
    print(k, "inércia:", round(m.inertia_, 1), "silhueta:", round(silhouette_score(X, m.labels_), 3))
''',
)
