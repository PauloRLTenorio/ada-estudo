import numpy as np
import pandas as pd
import streamlit as st

from core import ml
from core.lesson import Card, Lesson, Q

CARDS = [
    Card("Quando a ordem importa",
         "Em texto, áudio, séries de preços ou sensores, **a ordem dos dados carrega o significado**: “o cão mordeu o homem” ≠ “o homem mordeu o cão”. "
         "Uma rede densa ou convolucional comum não tem memória do que veio antes. As **redes recorrentes** foram criadas para dados em **sequência**."),
    Card("Rede neural recorrente (RNN)",
         "A RNN lê a sequência **um passo de cada vez** e mantém um **estado oculto** $h_t$ — uma espécie de memória — que resume o que viu até ali:\n\n"
         "$$h_t=\\tanh(W_x x_t+W_h h_{t-1}+b)$$\n\n"
         "Os **mesmos pesos** são reaproveitados em todos os passos (como o filtro da CNN reaproveita pesos no espaço). "
         "Saídas possíveis: uma por passo, ou uma só no final (classificar a frase inteira).", tipo="formula"),
    Card("O problema da memória curta",
         "Para aprender, o erro precisa voltar passo a passo no tempo. Esse sinal é **multiplicado repetidamente** pelos pesos recorrentes: "
         "se forem menores que 1, o gradiente **desaparece** (a rede esquece o começo da sequência); se forem maiores, **explode**. "
         "Por isso RNNs simples só enxergam dependências curtas.", tipo="cuidado",
         destaque="Gradiente que some = rede que não consegue ligar a causa distante ao efeito."),
    Card("LSTM e GRU: memória com portas",
         "A **LSTM** acrescenta uma **célula de memória** e três **portas** (valores entre 0 e 1) que controlam o fluxo:\n\n"
         "- **Esquecer**: o que descartar da memória.\n- **Entrada**: o que novo gravar.\n- **Saída**: o que mostrar ao exterior.\n\n"
         "A memória viaja por um “caminho expresso” quase sem multiplicações, o que preserva o gradiente por muito mais passos. A **GRU** é uma versão mais enxuta, com duas portas.", tipo="ideia"),
    Card("Aplicações e variantes",
         "Previsão de séries temporais, tradução, reconhecimento de fala, análise de sentimento, geração de texto.\n\n"
         "**Bidirecional**: lê a sequência nos dois sentidos (útil quando todo o contexto está disponível). "
         "**Seq2Seq (encoder-decoder)**: um *encoder* resume a entrada em um vetor e um *decoder* gera a saída (tradução).", tipo="ideia"),
    Card("Atenção: olhar para o que importa",
         "Resumir uma frase longa em **um** vetor é gargalo. A **atenção** deixa o decoder, a cada passo, **consultar todas as posições da entrada** e dar **pesos** maiores às mais relevantes:\n\n"
         "$$\\text{Atenção}(Q,K,V)=\\text{softmax}\\!\\left(\\frac{QK^{\\top}}{\\sqrt{d_k}}\\right)V$$\n\n"
         "$Q$ (*query*) é a pergunta, $K$ (*keys*) são os rótulos de cada posição e $V$ (*values*) o conteúdo; a similaridade $QK^\\top$ vira pesos pelo softmax.", tipo="formula"),
    Card("Transformers",
         "O **Transformer** abandona a recorrência e usa **só atenção** (*self-attention*: cada palavra olha para todas as outras na mesma frase). Vantagens: "
         "processa **tudo em paralelo** (treino muito mais rápido) e liga posições distantes diretamente. Como não há ordem implícita, soma-se um **codificador posicional**. "
         "Várias atenções em paralelo (*multi-head*) captam relações diferentes. É a base dos **grandes modelos de linguagem** (como o que você está lendo agora).", tipo="ideia"),
]

PALAVRAS = ["o", "gato", "perseguiu", "o", "rato", "porque", "ele", "estava", "com", "fome"]


def lab():
    t1, t2, t3 = st.tabs(["🧠 Memória de uma RNN", "🔦 Atenção (didática)", "🪟 Preparando séries para uma rede"])
    with t1:
        a, b = st.columns(2)
        w = a.slider("Peso recorrente (|W_h|)", 0.1, 1.5, 0.8, 0.05, key="t211w"); T = b.slider("Passos", 5, 40, 25, key="t211t")
        h = np.zeros(T); x = np.zeros(T); x[0] = 1.0
        for t in range(T):
            h[t] = np.tanh(w * (h[t - 1] if t else 0) + x[t] * 1.5)
        passos = np.arange(T); fator = w ** passos
        fig, (ax1, ax2) = ml.plt.subplots(1, 2, figsize=(10.5, 3.8))
        ax1.stem(passos, x, linefmt=ml.AMBAR, markerfmt="o", basefmt=" ", label="entrada (um pulso no passo 0)")
        ax1.plot(passos, h, color=ml.VERDE, lw=2.6, marker="o", ms=4, label="estado oculto h_t"); ax1.set_xlabel("passo"); ax1.legend(); ax1.set_title("Quanto tempo o pulso é lembrado?")
        ax2.semilogy(passos, np.maximum(fator, 1e-12), color=ml.ROSA, lw=2.6); ax2.axhline(1, color=ml.CINZA, ls="--"); ax2.set_xlabel("passos atrás"); ax2.set_ylabel("fator do gradiente ≈ W_h^t")
        ax2.set_title("Sinal de aprendizado que chega ao passado")
        ml.mostrar(fig)
        if w < .7:
            st.warning("Peso < 1: o estado esquece rápido e o fator do gradiente **desaparece** exponencialmente. A rede não consegue aprender dependências longas.")
        elif w > 1.1:
            st.error("Peso > 1: o fator do gradiente **explode** (a ativação tanh segura o estado, mas o treino fica instável).")
        else:
            st.success("Perto de 1 o sinal dura mais — é a zona frágil que a LSTM busca manter com suas portas.")
        st.caption("Modelo simplificado (1 neurônio, sem ruído) para mostrar a ideia: o que o estado guarda decai com |W_h|<1, e o mesmo fator multiplica o gradiente na volta.")
    with t2:
        st.markdown("Exemplo **didático**: cada palavra recebe dois números feitos à mão — *quão animada* (ser vivo) e *quão ligada a ação* — só para ver a atenção funcionar. "
                    "Num Transformer real esses vetores são **aprendidos** e têm centenas de dimensões.")
        emb = {"o": (0, 0), "gato": (1, .1), "perseguiu": (.1, 1), "rato": (.9, .15), "porque": (0, .2), "ele": (.9, .1), "estava": (.05, .5), "com": (0, .1), "fome": (.2, .8)}
        i = st.selectbox("Palavra que ‘pergunta’ (query)", [f"{k}: {p}" for k, p in enumerate(PALAVRAS)], index=6, key="t211q")
        temp = st.slider("Nitidez (escala √d)", 0.3, 4.0, 1.0, 0.1, key="t211temp")
        idx = int(i.split(":")[0])
        E = np.array([emb[p] for p in PALAVRAS], float)
        # Q = K = V = E (auto-atenção simplificada); o fator 3 só deixa os pesos mais nítidos
        S = (E @ E.T) * 3 / temp
        A = np.exp(S - S.max(1, keepdims=True)); A /= A.sum(1, keepdims=True)
        fig, (ax1, ax2) = ml.plt.subplots(1, 2, figsize=(11, 4), gridspec_kw={"width_ratios": [1, 1.2]})
        ax1.imshow(A, cmap="BuGn"); ax1.set_xticks(range(len(PALAVRAS))); ax1.set_xticklabels(PALAVRAS, rotation=60); ax1.set_yticks(range(len(PALAVRAS))); ax1.set_yticklabels(PALAVRAS)
        ax1.set_title("Pesos de atenção (linha = quem olha)"); ax1.grid(False)
        cores = [ml.AMBAR if j == idx else ml.VERDE for j in range(len(PALAVRAS))]
        ax2.bar(range(len(PALAVRAS)), A[idx], color=cores); ax2.set_xticks(range(len(PALAVRAS))); ax2.set_xticklabels(PALAVRAS, rotation=60); ax2.set_ylabel("peso"); ax2.set_title(f"Para onde “{PALAVRAS[idx]}” olha")
        ml.mostrar(fig)
        st.caption("Selecione **“ele”** (padrão): a atenção se concentra em **gato** e **rato** — candidatos a quem ‘ele’ se refere. "
                   "Em **“fome”**, olha sobretudo para **perseguiu** (e para si mesma). Aumente a nitidez e os pesos ficam mais concentrados; diminua e se espalham.")
    with t3:
        a, b = st.columns(2)
        janela = a.slider("Tamanho da janela (passos de entrada)", 2, 12, 5, key="t211j"); hor = b.slider("Horizonte da previsão", 1, 4, 1, key="t211h")
        serie = np.round(100 + 10 * np.sin(np.arange(40) / 3) + np.arange(40) * .8, 1)
        linhas = []
        for i in range(0, 8):
            if i + janela + hor > len(serie): break
            linhas.append({"X (entrada)": str(list(serie[i:i + janela])), "y (alvo)": str(list(serie[i + janela:i + janela + hor]))})
        st.dataframe(pd.DataFrame(linhas), width="stretch", hide_index=True)
        n_amostras = len(serie) - janela - hor + 1
        st.metric("Amostras geradas por janela deslizante", n_amostras)
        st.caption(f"Formato que uma RNN/LSTM espera: **(amostras, passos de tempo, variáveis)** = ({n_amostras}, {janela}, 1). "
                   "Lembre de **escalar** (MinMax) usando só o treino e de **separar treino e teste por tempo** — nunca embaralhe.")


LESSON = Lesson(
    id="sequencias-transformers", trilha="t2", num=11, parte="Parte 3 · Redes neurais",
    titulo="Sequências: RNN, LSTM, atenção e Transformers",
    ideia="Dar memória à rede — e depois trocar a memória sequencial por atenção em paralelo.",
    duracao="24 min", cards=CARDS, lab=lab, lab_titulo="Laboratório",
    quiz=[
        Q("O que o estado oculto de uma RNN representa?", ["Os pesos da camada de saída", "Um resumo do que foi visto até o passo atual", "O número de camadas", "A taxa de aprendizado"], 1, "É a memória da rede."),
        Q("O problema do gradiente desaparecendo em RNNs simples causa…", ["Treino mais rápido", "Dificuldade de aprender dependências de longo prazo", "Overfitting garantido", "Perda negativa"], 1, "O sinal de erro some ao voltar muitos passos."),
        Q("Qual o papel da porta de esquecimento da LSTM?", ["Aumentar o lote", "Decidir o que descartar da memória da célula", "Normalizar a entrada", "Calcular a perda"], 1, "Controla o que permanece na memória."),
        Q("A principal vantagem do Transformer sobre a RNN é…", ["Usar menos dados sempre", "Processar a sequência em paralelo e ligar posições distantes por atenção", "Não precisar de treino", "Ser sempre menor"], 1, "A atenção dispensa a recorrência."),
        Q("Em atenção, ‘Q·Kᵀ’ calcula…", ["A perda", "A similaridade entre consultas e chaves, que vira pesos", "Os valores", "O gradiente"], 1, "Depois do softmax, ponderam os valores V."),
    ],
    codigo='''
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers

# 1) janelas deslizantes a partir de uma série
serie = np.sin(np.arange(500) / 6) + np.random.normal(0, 0.1, 500)
J = 20
X = np.array([serie[i:i + J] for i in range(len(serie) - J)])[..., None]   # (amostras, passos, 1)
y = serie[J:]
corte = int(len(X) * 0.8)                                                    # separar por TEMPO

modelo = tf.keras.Sequential([
    layers.Input((J, 1)),
    layers.LSTM(32),
    layers.Dense(1),
])
modelo.compile(optimizer="adam", loss="mse")
modelo.fit(X[:corte], y[:corte], validation_data=(X[corte:], y[corte:]), epochs=20, batch_size=32)

# 2) atenção "na mão" (numpy): softmax(Q Kᵀ / √d) V
def atencao(Q, K, V):
    s = Q @ K.T / np.sqrt(K.shape[-1])
    p = np.exp(s - s.max(-1, keepdims=True)); p /= p.sum(-1, keepdims=True)
    return p @ V, p
''',
)
