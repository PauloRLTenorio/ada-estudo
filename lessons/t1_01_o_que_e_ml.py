import numpy as np
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression

from core import ml
from core.lesson import Card, Lesson, Q

CARDS = [
    Card("A receita ao contrário",
         "Imagine que você quer um programa que separe e-mails de **spam** dos e-mails normais.\n\n"
         "**Jeito tradicional:** você escreve as regras à mão. *Se o e-mail tem a palavra “prêmio”, é spam.* "
         "O computador só aplica as regras que você escreveu.\n\n"
         "**Jeito do aprendizado de máquina:** você não escreve regra nenhuma. Você mostra ao computador "
         "milhares de e-mails **já classificados** (isto é spam, isto não é) e ele **descobre sozinho** "
         "o que costuma aparecer em cada tipo.\n\n"
         "*Machine Learning* é só o nome em inglês para isso: **aprendizado de máquina**.",
         destaque="Programar: você dá as regras e o computador dá as respostas. Aprender: você dá exemplos com respostas e o computador descobre as regras."),
    Card("O que é um “modelo”?",
         "Chamamos de **modelo** o resultado do aprendizado: as regras que o computador descobriu, guardadas de um jeito "
         "que ele consegue usar para novos casos.\n\n"
         "**Treinar** um modelo é mostrar muitos exemplos para ele ajustar essas regras. "
         "Depois de treinado, você entrega um caso que ele nunca viu (um e-mail novo) e ele **prevê** a resposta.\n\n"
         "Pense em um aluno: estuda com exercícios resolvidos (treino) e depois faz uma prova com questões novas (uso real).",
         destaque="Treinar = aprender com exemplos. Prever = usar o que aprendeu em um caso novo."),
    Card("IA, Machine Learning e Deep Learning",
         "Você vai ouvir esses três nomes misturados. Eles são círculos que se encaixam, do maior para o menor:\n\n"
         "- **Inteligência Artificial (IA):** qualquer técnica que faz o computador resolver problemas que parecem exigir inteligência.\n"
         "- **Machine Learning (ML):** a parte da IA em que o computador **aprende a partir de dados**, em vez de seguir regras escritas à mão.\n"
         "- **Deep Learning (aprendizado profundo):** a parte do ML que usa **redes neurais** com muitas camadas. "
         "É muito boa com imagem, som e texto.\n\n"
         "Você vai ver os três ao longo das duas trilhas.",
         destaque="Todo Deep Learning é ML, e todo ML é IA. O contrário não vale."),
    Card("Aprender com a resposta na mão (supervisionado)",
         "O primeiro jeito de aprender é quando os exemplos **vêm com a resposta certa**. Chama-se aprendizado **supervisionado**, "
         "porque é como ter um professor corrigindo.\n\n"
         "Os dados ficam em uma tabela. Cada **linha** é um exemplo (um imóvel, um cliente). Dois nomes que você vai usar o curso inteiro:\n\n"
         "- **features** (características): as colunas que *descrevem* o exemplo, como área, bairro e idade do imóvel.\n"
         "- **target** (alvo): a coluna com a resposta que você quer prever, como o preço.\n\n"
         "Conforme o tipo de alvo, o problema ganha um nome:\n\n"
         "- alvo é um **número** (preço, temperatura) → **regressão**;\n"
         "- alvo é uma **categoria** (spam ou não spam, espécie da flor) → **classificação**.",
         destaque="Número para prever → regressão. Categoria para prever → classificação."),
    Card("Aprender sem a resposta (não supervisionado)",
         "No segundo jeito **não existe resposta certa** na tabela. Só existem as características. "
         "O computador procura **estrutura** sozinho, e o uso mais comum é descobrir **grupos**.\n\n"
         "Exemplo: uma loja tem os dados de compra de milhares de clientes, mas ninguém disse quem é “cliente econômico” "
         "ou “cliente de luxo”. Você pede ao computador que **agrupe quem se comporta de forma parecida**. "
         "Esse trabalho se chama **clusterização** (cluster = grupo).\n\n"
         "O algoritmo mais conhecido para isso é o **K-means**. Ele funciona assim:\n\n"
         "1. Você escolhe **quantos grupos** quer (esse número se chama **k**).\n"
         "2. Ele coloca k “centros” e agrupa cada ponto com o centro **mais próximo**.\n"
         "3. Ele ajusta os centros e repete, até os grupos pararem de mudar.\n\n"
         "No laboratório você vai ver isso acontecer.",
         destaque="K-means agrupa por proximidade, sem usar resposta nenhuma. Você escolhe o número de grupos (k)."),
    Card("Aprender por tentativa e erro (reforço) e o “profundo”",
         "Há outros dois nomes que aparecem junto:\n\n"
         "- **Aprendizado por reforço:** um “agente” tenta ações, ganha **recompensa** quando acerta e **punição** quando erra, "
         "e aprende por tentativa e erro. Exemplo: um robô aprendendo a andar ganha pontos enquanto não cai.\n"
         "- **Deep Learning:** não é um quarto jeito de aprender. É uma *técnica* (redes neurais em camadas) que pode ser usada "
         "dentro dos jeitos anteriores. Exemplo: reconhecer rostos em fotos.\n\n"
         "Nesta trilha o foco é o supervisionado. O não supervisionado volta na Trilha 2.",
         destaque="Reforço aprende com recompensa. Deep Learning é uma técnica, não um jeito de aprender."),
    Card("As etapas de um projeto de dados",
         "Um projeto de dados costuma seguir um roteiro chamado **CRISP-DM**. Ele não é uma linha reta: dá para voltar atrás.\n\n"
         "1. Entender o **negócio** (qual problema real queremos resolver?)\n"
         "2. Entender os **dados** (o que temos? está completo?)\n"
         "3. **Preparar** os dados (limpar, organizar)\n"
         "4. **Modelar** (treinar o modelo)\n"
         "5. **Avaliar** (ele acerta o suficiente?)\n"
         "6. **Usar e acompanhar** (colocar para funcionar e ver se continua bom)\n\n"
         "Modelar é só uma etapa. Boa parte do tempo vai para os dados e para a avaliação.",
         tipo="dica",
         destaque="Se o modelo vai mal, volte uma etapa antes de trocar de algoritmo."),
    Card("Quando vale a pena usar ML?",
         "ML ajuda quando:\n\n"
         "1. você tem **muitos dados** de boa qualidade;\n"
         "2. as regras são **difíceis de escrever** (como reconhecer uma pessoa numa foto);\n"
         "3. o padrão **muda com o tempo** e o sistema precisa se atualizar.\n\n"
         "Se há poucos dados, ou a regra é simples e conhecida (“desconto de 10% para compras acima de 100 reais”), "
         "uma conta ou uma regra de negócio resolve melhor, e é mais barata e fácil de explicar.",
         tipo="cuidado",
         destaque="ML não é sempre a resposta. Os dados decidem se ele é possível."),
]

CENARIOS = {
    "Prever o valor de venda de um imóvel": (
        "Supervisionado · regressão",
        "Há exemplos com resposta (imóveis com preço conhecido) e a resposta é um **número**."),
    "Decidir se uma transação é fraude ou não": (
        "Supervisionado · classificação",
        "Há exemplos já marcados (fraude / não fraude) e a resposta é uma **categoria**."),
    "Separar clientes em grupos de comportamento parecido, sem ninguém ter dito os grupos antes": (
        "Não supervisionado · clusterização",
        "Não existe resposta pronta; o computador só procura **grupos parecidos**."),
    "Um robô aprendendo a andar ganhando pontos quando não cai": (
        "Por reforço",
        "Ele aprende por **tentativa e erro**, guiado por recompensa."),
    "Estimar a temperatura de amanhã a partir do histórico": (
        "Supervisionado · regressão",
        "Há histórico com resposta conhecida e o que se quer prever é um **número**."),
}
TIPOS = ["Supervisionado · regressão", "Supervisionado · classificação", "Não supervisionado · clusterização", "Por reforço"]


def lab():
    st.markdown("### Parte 1 · Os mesmos pontos, dois jeitos de aprender")
    sep = st.slider(
        "Distância entre os dois grupos de pontos", 0.5, 4.0, 2.4, 0.1, key="t101s",
        help="Valor pequeno: os dois grupos se misturam. Valor grande: ficam bem afastados e fáceis de separar.")
    n = 240
    rng = np.random.default_rng(3)
    X = np.vstack([rng.normal([-sep / 2, 0], 1, (n // 2, 2)), rng.normal([sep / 2, 0.4], 1, (n - n // 2, 2))])
    y = np.r_[np.zeros(n // 2), np.ones(n - n // 2)].astype(int)

    sup = LogisticRegression().fit(X, y)
    acc = float((sup.predict(X) == y).mean())
    km = KMeans(2, n_init=10, random_state=0).fit(X)
    conc = float((km.labels_ == y).mean())
    conc = max(conc, 1 - conc)  # o K-means numera os grupos como quiser: 0 e 1 podem vir trocados

    col_a, col_b = st.columns(2)
    with col_a:
        f, ax = ml.fig(5.2, 4)
        ml.fronteira(ax, sup, X, y, titulo=f"Com a resposta (cores) — acerta {acc:.0%}")
        ml.mostrar(f)
        st.caption("O modelo **vê as cores** (a resposta) e aprende onde passa a linha que separa as duas.")
    with col_b:
        f, ax = ml.fig(5.2, 4)
        for c in range(2):
            m = km.labels_ == c
            ax.scatter(X[m, 0], X[m, 1], s=22, color=ml.CLASSES[c], edgecolor="white", linewidth=.6)
        ax.scatter(*km.cluster_centers_.T, marker="X", s=160, color="#1d2b2a", edgecolor="white")
        ax.set_title("Sem a resposta — K-means com k = 2"); ax.grid(False)
        ml.mostrar(f)
        st.caption("O modelo **não vê cor nenhuma**; agrupa só pela proximidade. Os **X** pretos são os centros dos grupos.")
    st.info(f"Os grupos que o K-means achou, sem ver as respostas, coincidem com os grupos reais em **{conc:.0%}** dos pontos.")

    st.markdown("### Parte 2 · Que tipo de aprendizado é este problema?")
    cen = st.selectbox("Escolha uma situação", list(CENARIOS), key="t101c")
    palpite = st.radio("Seu palpite", TIPOS, index=None, key="t101p")
    if palpite:
        certo, motivo = CENARIOS[cen]
        if palpite == certo:
            st.success(f"Isso mesmo. {motivo}")
        else:
            st.warning(f"Quase. O esperado era **{certo}**. {motivo}")


LESSON = Lesson(
    id="o-que-e-ml", trilha="t1", num=1, parte="Parte 1 · Primeiros passos",
    titulo="O que é Machine Learning",
    ideia="Em vez de escrever as regras, você mostra exemplos e deixa o computador descobri-las.",
    duracao="10 min",
    cards=CARDS, lab=lab, lab_titulo="Laboratório",
    lab_objetivo="Você vai ver, lado a lado, a **mesma nuvem de pontos** analisada de dois jeitos: com a resposta (supervisionado) e sem ela (não supervisionado). "
                 "Depois vai treinar o olho para reconhecer o tipo de aprendizado de cada problema.\n\n"
                 "- **Parte 1:** só há um controle. Ele afasta ou aproxima os dois grupos de pontos.\n"
                 "- **Parte 2:** escolha uma situação e marque o tipo de aprendizado. Você recebe a explicação na hora.",
    lab_observe="- À esquerda, o modelo sabe as cores e aprende a **linha** que separa os grupos. À direita, ele não sabe cor nenhuma e acha os grupos pela **proximidade**.\n"
                "- Com os grupos bem afastados, os dois jeitos chegam ao mesmo resultado. Aproxime os grupos e veja os dois errarem mais: quando os dados se misturam, nenhum modelo faz milagre.\n"
                "- O sem-resposta ainda funciona, mas só **sugere grupos**. Quem dá nome a eles (“clientes econômicos”) é você.",
    quiz=[
        Q("O que diferencia aprendizado de máquina da programação tradicional?",
          ["As regras são escritas por uma pessoa e o computador só executa",
           "O computador descobre as regras a partir de exemplos",
           "Ele não precisa de dados",
           "Ele só funciona com imagens"], 1,
          "No ML você entrega exemplos (com respostas, no supervisionado) e o computador produz as regras: o modelo."),
        Q("Você quer prever se um cliente vai cancelar o serviço (sim ou não), e já tem o histórico com a resposta de cada um. Que tipo de problema é?",
          ["Regressão", "Classificação supervisionada", "Clusterização", "Aprendizado por reforço"], 1,
          "Há resposta conhecida e ela é uma categoria (sim/não): classificação supervisionada."),
        Q("Você tem os dados de compra de milhares de clientes, mas ninguém indicou os grupos. O que o K-means faz?",
          ["Prevê o preço da próxima compra de cada cliente",
           "Treina um robô com recompensas",
           "Agrupa os clientes parecidos, sem usar nenhuma resposta pronta",
           "Confere se o cliente é fraude"], 2,
          "K-means é não supervisionado: você diz quantos grupos quer (k) e ele agrupa por proximidade."),
        Q("Qual afirmação sobre Deep Learning é correta?",
          ["É sinônimo de qualquer ML", "É uma técnica de ML que usa redes neurais em várias camadas",
           "Só serve para tabelas de números", "Dispensa dados de treino"], 1,
          "Deep Learning está dentro do ML, que está dentro da IA."),
    ],
    codigo='''
import numpy as np
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression

# Criamos 200 pontos em 2D, em dois grupos: o 0 (à esquerda) e o 1 (à direita)
rng = np.random.default_rng(3)
X = np.vstack([rng.normal([-1, 0], 1, (100, 2)), rng.normal([1, 0.4], 1, (100, 2))])   # as features
y = np.r_[np.zeros(100), np.ones(100)]                                                  # o target (a resposta)

# SUPERVISIONADO: o modelo aprende olhando X e a resposta y
clf = LogisticRegression().fit(X, y)
print("acertos do supervisionado:", clf.score(X, y))

# NÃO SUPERVISIONADO: o modelo recebe só X e agrupa por proximidade
km = KMeans(n_clusters=2, n_init=10, random_state=0).fit(X)
print("quantos pontos em cada grupo:", np.bincount(km.labels_))
''',
)
