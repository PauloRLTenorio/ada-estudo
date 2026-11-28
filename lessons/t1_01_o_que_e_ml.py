import numpy as np
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, adjusted_rand_score

from core import ml
from core.lesson import Card, Lesson, Q

CARDS = [
    Card("Inverter a receita da programação",
         "Na programação tradicional você escreve as **regras** e o computador aplica nos **dados** para dar **respostas**.\n\n"
         "No aprendizado de máquina a conversa se inverte: você entrega **dados e respostas** e o computador **descobre as regras**. "
         "Essas regras descobertas são o **modelo**.",
         destaque="Programar = regras + dados → respostas. Aprender = dados + respostas → regras."),
    Card("IA, Machine Learning e Deep Learning",
         "São círculos que se encaixam:\n\n"
         "- **Inteligência Artificial**: qualquer técnica que faz o computador resolver problemas imitando o raciocínio humano.\n"
         "- **Machine Learning**: dentro da IA, sistemas que melhoram a partir da **experiência (dados)** sem regras escritas à mão.\n"
         "- **Deep Learning**: dentro do ML, redes neurais com muitas camadas, ótimas para imagem, som e texto.\n\n"
         "Você vai percorrer os três ao longo das duas trilhas.",
         destaque="Todo Deep Learning é ML, todo ML é IA — mas o contrário não vale."),
    Card("Quatro jeitos de aprender",
         "É comum organizar o território em quatro famílias:\n\n"
         "1. **Supervisionado** — há uma resposta conhecida (o *alvo*, ou *target*) para aprender.\n"
         "2. **Não supervisionado** — não há resposta; o modelo procura estrutura (grupos, padrões).\n"
         "3. **Por reforço** — um agente tenta, recebe recompensa ou punição e aprende por tentativa e erro.\n"
         "4. **Profundo (Deep Learning)** — redes neurais em camadas; pode ser usado nos outros três.\n\n"
         "Nesta trilha o foco é o **supervisionado**; o não supervisionado aparece na Trilha 2."),
    Card("Supervisionado: features e target",
         "Cada linha da sua tabela é um exemplo. As colunas que descrevem o exemplo são as **features** (variáveis de entrada, `X`); "
         "a coluna que você quer prever é o **target** (`y`).\n\n"
         "- Target **numérico** (preço, temperatura) → **regressão**.\n"
         "- Target **categórico** (fraude / não fraude, espécie da flor) → **classificação**.\n\n"
         "Quase tudo que vem a seguir é variação dessa ideia: aprender uma função que leva de `X` a `y`.",
         destaque="Número → regressão. Categoria → classificação."),
    Card("Não supervisionado: achar estrutura",
         "Sem `y`, só existe `X`. O modelo procura **grupos** parecidos (clusterização, como o K-means) ou **resume** as variáveis em poucas dimensões (redução de dimensionalidade, como o PCA).\n\n"
         "É útil para segmentar clientes, detectar comportamento fora do padrão ou explorar dados novos. "
         "Como não há resposta certa, a avaliação é mais delicada — por isso vem depois, na Trilha 2."),
    Card("O ciclo de um projeto (CRISP-DM)",
         "Um projeto de dados raramente é linear. O modelo de processo **CRISP-DM** descreve etapas que se repetem:\n\n"
         "1. Entender o **negócio**\n2. Entender os **dados**\n3. **Preparar** os dados\n4. **Modelar**\n5. **Avaliar**\n6. **Implantar** e monitorar\n\n"
         "Modelar é só uma parte. A maior parte do tempo vai para dados e avaliação.",
         tipo="dica",
         destaque="Se o modelo vai mal, volte uma etapa antes de trocar de algoritmo."),
    Card("Quando vale a pena usar ML?",
         "ML brilha quando: (1) há **muitos dados** históricos de boa qualidade; (2) as regras são **difíceis de escrever** (reconhecer uma foto, detectar fraude); "
         "(3) o padrão **muda** e o sistema precisa se atualizar com dados novos.\n\n"
         "Quando há poucos dados ou as regras são simples e conhecidas, uma estatística descritiva ou uma regra de negócio costuma bastar — e é mais barata e explicável.",
         tipo="cuidado",
         destaque="ML não é sempre a resposta; os dados decidem se ele é viável."),
]

CENARIOS = {
    "Prever o valor de venda de um imóvel": "Supervisionado · regressão",
    "Decidir se uma transação é fraude ou não": "Supervisionado · classificação",
    "Separar clientes em grupos de comportamento parecido, sem rótulos prévios": "Não supervisionado · clusterização",
    "Um robô aprendendo a andar ganhando pontos quando não cai": "Por reforço",
    "Reconhecer rostos em fotos usando uma rede neural de muitas camadas": "Profundo (Deep Learning)",
    "Estimar a temperatura de amanhã a partir do histórico": "Supervisionado · regressão",
}
TIPOS = ["Supervisionado · regressão", "Supervisionado · classificação", "Não supervisionado · clusterização",
         "Por reforço", "Profundo (Deep Learning)"]


def lab():
    st.markdown("### Os mesmos pontos, dois jeitos de aprender")
    c1, c2, c3 = st.columns(3)
    n = c1.slider("Quantidade de pontos", 60, 600, 240, 20, key="t101n")
    sep = c2.slider("Separação entre os grupos", 0.5, 4.0, 2.4, 0.1, key="t101s")
    k = c3.slider("Grupos que o K-means procura", 2, 6, 2, key="t101k")
    rng = np.random.default_rng(3)
    X = np.vstack([rng.normal([-sep / 2, 0], 1, (n // 2, 2)), rng.normal([sep / 2, 0.4], 1, (n - n // 2, 2))])
    y = np.r_[np.zeros(n // 2), np.ones(n - n // 2)].astype(int)

    sup = LogisticRegression().fit(X, y)
    acc = accuracy_score(y, sup.predict(X))
    km = KMeans(k, n_init=10, random_state=0).fit(X)
    ari = adjusted_rand_score(y, km.labels_)

    col_a, col_b = st.columns(2)
    with col_a:
        f, ax = ml.fig(5.2, 4)
        ml.fronteira(ax, sup, X, y, titulo=f"Supervisionado — acerta {acc:.0%}")
        ml.mostrar(f)
        st.caption("Aqui o modelo **vê as cores** (o alvo) e aprende a fronteira entre elas.")
    with col_b:
        f, ax = ml.fig(5.2, 4)
        for c in range(k):
            m = km.labels_ == c
            ax.scatter(X[m, 0], X[m, 1], s=22, color=ml.CLASSES[c % 4], edgecolor="white", linewidth=.6)
        ax.scatter(*km.cluster_centers_.T, marker="X", s=160, color="#1d2b2a", edgecolor="white")
        ax.set_title(f"Não supervisionado — {k} grupos encontrados"); ax.grid(False)
        ml.mostrar(f)
        st.caption("Aqui o modelo **não vê cor nenhuma**; descobre grupos só pela proximidade. Os X são os centros.")
    st.info(f"Concordância dos grupos com as classes reais (ARI): **{ari:.2f}** — "
            "perto de 1 quando os grupos estão bem separados e k = 2; diminua a separação e veja cair.")

    st.markdown("### Qual tipo de aprendizado é este problema?")
    cen = st.selectbox("Escolha um cenário", list(CENARIOS), key="t101c")
    palpite = st.radio("Seu palpite", TIPOS, index=None, key="t101p")
    if palpite:
        if palpite == CENARIOS[cen]:
            st.success("Isso mesmo.")
        else:
            st.warning(f"Quase. O esperado era: **{CENARIOS[cen]}**.")


LESSON = Lesson(
    id="o-que-e-ml", trilha="t1", num=1, parte="Parte 1 · Primeiros passos",
    titulo="O que é Machine Learning",
    ideia="Em vez de escrever as regras, você mostra exemplos e deixa o computador descobri-las.",
    duracao="10 min",
    cards=CARDS, lab=lab, lab_titulo="Laboratório",
    quiz=[
        Q("O que diferencia aprendizado de máquina da programação tradicional?",
          ["As regras são escritas por humanos e o computador só executa",
           "O computador descobre as regras a partir de dados (e respostas)",
           "Ele não precisa de dados",
           "Ele só funciona com imagens"], 1,
          "No ML você fornece dados (e, no supervisionado, as respostas) e o algoritmo produz as regras — o modelo."),
        Q("Você quer prever se um cliente vai cancelar o serviço (sim/não). Qual é o tipo de problema?",
          ["Regressão", "Classificação supervisionada", "Clusterização", "Reforço"], 1,
          "O alvo é uma categoria conhecida (sim/não): classificação supervisionada."),
        Q("Em qual situação o K-means é uma boa escolha?",
          ["Quando você tem o rótulo de cada exemplo", "Quando quer prever um preço",
           "Quando quer descobrir grupos sem rótulos prévios", "Quando quer treinar um agente com recompensas"], 2,
          "K-means é não supervisionado: agrupa por proximidade, sem alvo."),
        Q("Qual afirmação sobre Deep Learning é correta?",
          ["É sinônimo de qualquer ML", "É um subconjunto do ML baseado em redes neurais em várias camadas",
           "Só serve para dados tabulares", "Dispensa dados de treino"], 1,
          "Deep Learning ⊂ Machine Learning ⊂ IA."),
    ],
    codigo='''
import numpy as np
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression

# dois grupos de pontos em 2D
rng = np.random.default_rng(3)
X = np.vstack([rng.normal([-1, 0], 1, (100, 2)), rng.normal([1, 0.4], 1, (100, 2))])
y = np.r_[np.zeros(100), np.ones(100)]

# SUPERVISIONADO: aprende com X e y
clf = LogisticRegression().fit(X, y)
print("acurácia:", clf.score(X, y))

# NÃO SUPERVISIONADO: só X
km = KMeans(n_clusters=2, n_init=10, random_state=0).fit(X)
print("tamanho dos grupos:", np.bincount(km.labels_))
''',
)
