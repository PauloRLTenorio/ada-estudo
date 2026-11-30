import numpy as np
import streamlit as st

from core import ml
from core.lesson import Card, Lesson, Q

CARDS = [
    Card("Redes decoram com facilidade",
         "Uma rede tem **muitos parâmetros**. Com poucos dados, ela consegue memorizar o treino inteiro: a **perda** (o erro) de treino despenca enquanto a de **validação** sobe. "
         "É o mesmo overfitting da Trilha 1, só que em escala maior. As técnicas desta parada são o cinto de segurança.",
         destaque="Perda de treino caindo e perda de validação subindo = a rede está decorando."),
    Card("Early stopping: parar na hora certa",
         "Acompanhe a **perda de validação** a cada época. Quando ela **para de melhorar** (e começa a subir) por algumas épocas seguidas (a *paciência*), **pare o treino** "
         "e fique com os pesos da melhor época. É a técnica mais barata: não muda o modelo, só decide **quando parar**.",
         destaque="Treinar mais nem sempre é melhor. O ponto ótimo está no mínimo da curva de validação."),
    Card("Regularização L2 (weight decay)",
         "É a mesma ideia do Ridge da Trilha 1: soma à perda uma penalidade pelo tamanho dos pesos. $L = L_{dados}+\\lambda\\sum w^2$. "
         "Manter os pesos pequenos torna a função mais suave. O $\\lambda$ (lambda) é a força da penalidade. No scikit-learn é o `alpha`; no Keras, `kernel_regularizer`.",
         tipo="formula"),
    Card("Dropout: desligar neurônios ao acaso",
         "Durante o **treino**, a cada passo, o dropout **desliga ao acaso** uma fração $p$ dos neurônios (por exemplo, de 20% a 50%). Assim nenhum neurônio pode depender demais de outro, "
         "e a rede aprende representações **redundantes e robustas**, como um conjunto de redes menores.\n\n"
         "No **teste e no uso** o dropout é desligado e todos os neurônios trabalham. Para manter a escala, o que sobrou no treino é dividido por $(1-p)$.",
         tipo="ideia"),
    Card("Batch Normalization",
         "Normaliza as saídas de uma camada **por mini-lote** (deixa média 0 e variância 1) e depois aplica uma escala $\\gamma$ e um deslocamento $\\beta$ que **a própria rede aprende**. "
         "Isso estabiliza e **acelera o treino**, permite taxas de aprendizado maiores e tem um leve efeito regularizador. "
         "Costuma ficar **entre** a camada densa (ou convolucional) e a ativação.", tipo="dica"),
    Card("Outras defesas",
         "- **Mais dados** e **data augmentation** (gerar variações dos dados: girar, recortar, acrescentar ruído).\n"
         "- **Reduzir a capacidade:** menos camadas e menos neurônios.\n"
         "- **Conjunto de validação** sempre.\n\n"
         "Receita comum: comece com um modelo pequeno que subajusta, aumente até sobreajustar e então combine *early stopping + dropout + L2*.", tipo="cuidado"),
]


@st.cache_data(show_spinner=False)
def _rodar(l2, drop, n_tr, ep, h, seed=0):
    X, y = ml.dados2d("Luas", n_tr + 400, .45, seed=11)
    Xtr, ytr, Xva, yva = X[:n_tr], y[:n_tr], X[n_tr:], y[n_tr:]
    mu, sd = Xtr.mean(0), Xtr.std(0); Xtr = (Xtr - mu) / sd; Xva = (Xva - mu) / sd
    net = ml.RedeNumpy(2, h, "tanh", lr=.15, l2=l2, dropout=drop, seed=seed).treinar(Xtr, ytr, ep, Xva, yva)
    gx, gy = ml.malha(Xtr, .05)
    P = net.prever_proba(np.c_[gx.ravel(), gy.ravel()])[0].reshape(gx.shape)
    return Xtr, ytr, gx, gy, P, net.hist_treino, net.hist_val, float((net.predict(Xva) == yva).mean())


def lab():
    t1, t2, t3 = st.tabs(["📉 Overfitting, early stopping, L2 e dropout", "🎲 Dropout em ação", "🎚️ Batch Normalization"])
    with t1:
        a, b, c, d, e = st.columns(5)
        n = a.slider("Exemplos de treino", 20, 200, 50, 10, key="t208n", help="Quantos exemplos a rede usa para aprender."); h = b.slider("Neurônios ocultos", 4, 64, 32, 4, key="t208h", help="O tamanho da rede.")
        l2 = c.select_slider("L2 (λ)", [0.0, 0.0001, 0.001, 0.01, 0.05], value=0.0, key="t208l2", help="A força da penalidade nos pesos. 0 = sem regularização.")
        dr = d.select_slider("Dropout (p)", [0.0, 0.1, 0.3, 0.5], value=0.0, key="t208dr", help="Fração de neurônios desligados a cada passo do treino."); ep = e.slider("Épocas", 20, 600, 400, 20, key="t208ep", help="Por quantas passadas completas a rede treina.")
        Xtr, ytr, gx, gy, P, ht, hv, acc = _rodar(l2, dr, n, ep, h)
        melhor = int(np.argmin(hv))
        fig, (ax1, ax2) = ml.plt.subplots(1, 2, figsize=(10.8, 4))
        ax1.plot(ht, color=ml.VERDE, lw=2.4, label="treino"); ax1.plot(hv, color=ml.ROSA, lw=2.4, label="validação")
        ax1.axvline(melhor, color=ml.AMBAR, lw=2, ls="--", label=f"early stopping (época {melhor + 1})"); ax1.set_xlabel("época"); ax1.set_ylabel("perda"); ax1.legend(); ax1.set_title("Curvas de aprendizado")
        ax2.contourf(gx, gy, P, levels=np.linspace(0, 1, 11), cmap="BrBG_r", alpha=.55); ax2.contour(gx, gy, P, levels=[.5], colors="#1d2b2a", linewidths=2.2)
        for k in (0, 1): ax2.scatter(Xtr[ytr == k, 0], Xtr[ytr == k, 1], s=22, color=ml.CLASSES[k], edgecolor="white")
        ax2.set_title(f"Fronteira ao fim do treino — validação {acc:.0%}"); ax2.grid(False)
        ml.mostrar(fig)
        k1, k2, k3 = st.columns(3)
        k1.metric("Menor perda de validação", f"{hv[melhor]:.3f}"); k2.metric("Perda de validação final", f"{hv[-1]:.3f}", delta=f"{hv[-1] - hv[melhor]:+.3f}", delta_color="inverse")
        k3.metric("Parâmetros", 2 * h + h + h + 1)
        st.caption("Sem regularização e com poucos dados, a curva de validação **desce e depois sobe** enquanto a de treino só desce — overfitting. "
                   "Pare na linha laranja (early stopping), ou ligue L2/dropout e veja a curva de validação se comportar melhor e a fronteira ficar mais suave.")
    with t2:
        a, b = st.columns(2)
        p = a.slider("Taxa de dropout p", 0.0, 0.9, 0.4, 0.05, key="t208p", help="Fração de neurônios desligados a cada passo."); neu = b.slider("Neurônios na camada", 6, 40, 20, 2, key="t208ne", help="Quantos neurônios a camada tem.")
        r = np.random.default_rng(int(p * 100) + neu)
        fig, axs = ml.plt.subplots(5, 1, figsize=(9, 2.6), sharex=True)
        for i, ax in enumerate(axs):
            mask = (r.random(neu) > p)
            ax.bar(range(neu), np.ones(neu), color=[ml.VERDE if m_ else "#d9d0ba" for m_ in mask]); ax.set_yticks([]); ax.set_ylabel(f"passo {i + 1}", rotation=0, labelpad=26, fontsize=8)
            ax.grid(False)
        axs[-1].set_xlabel("neurônio (verde = ativo, cinza = desligado neste passo)")
        ml.mostrar(fig)
        st.caption(f"A cada passo de treino um conjunto **diferente** de neurônios é sorteado. Com p = {p:.2f}, em média {(1 - p) * 100:.0f}% ficam ativos e suas saídas são multiplicadas por 1/(1−p) = {1 / (1 - p):.2f}. "
                   "No teste, **todos** ficam ligados.")
    with t3:
        a, b, c = st.columns(3)
        mu = a.slider("Média das ativações", -5.0, 5.0, 3.0, .5, key="t208mu"); sd = b.slider("Desvio das ativações", 0.5, 6.0, 3.0, .5, key="t208sd")
        gam = c.slider("γ (escala aprendida)", 0.2, 3.0, 1.0, .1, key="t208g"); bet = st.slider("β (deslocamento aprendido)", -2.0, 2.0, 0.0, .1, key="t208b")
        r = np.random.default_rng(2); z = r.normal(mu, sd, 2000); zn = (z - z.mean()) / z.std(); zo = gam * zn + bet
        fig, (ax1, ax2) = ml.plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
        ax1.hist(z, bins=40, color=ml.AMBAR, alpha=.85); ax1.set_title(f"Antes (μ={z.mean():.1f}, σ={z.std():.1f})")
        ax2.hist(zo, bins=40, color=ml.VERDE, alpha=.85); ax2.set_title(f"Depois do BatchNorm (μ={zo.mean():.1f}, σ={zo.std():.1f})")
        ml.mostrar(fig)
        st.caption("O BatchNorm leva a distribuição para média 0 e desvio 1 e **devolve** a flexibilidade com γ e β, que a rede aprende. Assim cada camada recebe entradas bem comportadas.")


LESSON = Lesson(
    id="regularizacao-redes", trilha="t2", num=8, parte="Parte 3 · Redes neurais",
    titulo="Regularização de redes: early stopping, dropout e batch normalization",
    ideia="Redes decoram com facilidade; estas técnicas as obrigam a generalizar.",
    duracao="18 min", cards=CARDS, lab=lab, lab_titulo="Laboratório",
    lab_objetivo='Três abas.\n\n- **Aba 1:** a rede aprende com poucos dados. *Exemplos de treino* e *Neurônios ocultos* controlam o tamanho do problema. *L2 (λ)* e *Dropout (p)* são as defesas. *Épocas* é por quanto tempo ela treina.\n- **Aba 2:** vê o dropout sorteando neurônios a cada passo de treino. *p* é a fração desligada.\n- **Aba 3:** vê o que a Batch Normalization faz com uma distribuição. *γ* e *β* são os valores que a rede aprende.',
    lab_observe='- **Aba 1:** sem regularização e com poucos dados, a curva de validação **desce e depois sobe** enquanto a de treino só desce: overfitting. A linha laranja marca o melhor momento para parar (early stopping). Ligue L2 ou dropout e a validação se comporta melhor.\n- **Aba 2:** a cada passo, um grupo **diferente** de neurônios fica ativo (verde). No teste, **todos** ficam ligados.\n- **Aba 3:** a distribuição que era larga e deslocada passa a ter média 0 e desvio 1, e γ e β devolvem flexibilidade.',
    quiz=[
        Q("O early stopping interrompe o treino quando…", ["O erro de treino chega a zero", "A perda de validação deixa de melhorar", "Acabam as épocas fixas", "A taxa de aprendizado é 0"], 1,
          "Assim se fica com a melhor generalização."),
        Q("Durante a avaliação e o uso, o dropout…", ["Continua desligando neurônios", "É desativado (todos os neurônios ficam ativos)", "Dobra a taxa", "Remove camadas"], 1, "É uma técnica só do treino."),
        Q("A Batch Normalization…", ["Normaliza as saídas por mini-lote e aprende γ e β", "Normaliza só a entrada, uma vez", "Remove outliers", "Substitui a função de perda"], 0, "Isso estabiliza e acelera o treino."),
        Q("Um sinal clássico de overfitting em uma rede é…", ["Perda de treino e de validação caindo juntas", "Perda de treino caindo e a de validação subindo", "Perda constante", "Acurácia de 50%"], 1,
          "A rede está memorizando o treino."),
        Q("O que a regularização L2 faz com os pesos da rede?", ["Aumenta os pesos", "Penaliza pesos grandes, mantendo-os pequenos", "Zera todos os pesos", "Troca a função de ativação"], 1,
          "É a mesma ideia do Ridge: uma penalidade pelo tamanho dos pesos deixa a função mais suave."),
    ],
    codigo='''
# Keras / TensorFlow: uma rede regularizada com early stopping. Instale com: pip install tensorflow
import tensorflow as tf
from tensorflow.keras import layers, regularizers, callbacks

modelo = tf.keras.Sequential([
    layers.Input((20,)),
    layers.Dense(64, kernel_regularizer=regularizers.l2(1e-3)),   # L2: penaliza pesos grandes
    layers.BatchNormalization(),                                  # normaliza antes da ativação
    layers.Activation("relu"),
    layers.Dropout(0.3),                                          # desliga 30% dos neurônios no treino
    layers.Dense(32, activation="relu"),
    layers.Dropout(0.3),
    layers.Dense(1, activation="sigmoid"),
])
modelo.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="binary_crossentropy", metrics=["accuracy"])

# Early stopping: para quando a perda de validação não melhora por 10 épocas e volta aos melhores pesos
parar = callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)
historico = modelo.fit(X_tr, y_tr, validation_split=0.2, epochs=200, batch_size=32, callbacks=[parar])
''',
)
