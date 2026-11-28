import numpy as np
import streamlit as st

from core import audio, ml
from core.lesson import Card, Lesson, Q

CARDS = [
    Card("O som é um sinal ao longo do tempo",
         "Som é variação de **pressão do ar** no tempo. Um microfone a converte em uma tensão elétrica — um **sinal unidimensional**: um número (amplitude) para cada instante. "
         "Três propriedades básicas: **amplitude** (volume), **frequência** (agudo/grave, em Hz — ciclos por segundo) e **fase**. "
         "Uma nota pura é uma senoide; sons reais são **somas de muitas senoides**."),
    Card("Digitalizar: amostragem e quantização",
         "O computador guarda o sinal como uma lista de números tirados a intervalos regulares:\n\n"
         "- **Taxa de amostragem** (Hz): quantas amostras por segundo — 16 kHz é comum para voz, 44,1 kHz para música.\n"
         "- **Quantização**: quantos bits por amostra (16 bits = 65.536 níveis).\n\n"
         "O **teorema de Nyquist** diz que, para representar uma frequência $f$, é preciso amostrar a **mais de $2f$**. Abaixo disso ocorre **aliasing**: a frequência “dobra” e aparece como uma falsa, mais grave.",
         tipo="formula", destaque="Taxa de amostragem ≥ 2 × a maior frequência que importa."),
    Card("Tempo × frequência: a transformada de Fourier",
         "No domínio do **tempo** vemos a forma de onda; no domínio da **frequência** vemos **quais senoides** compõem o som e quanto de cada. A **transformada de Fourier (FFT)** faz a conversão. "
         "Uma nota pura vira **um pico**; uma voz vira vários picos (a fundamental e seus harmônicos).", tipo="ideia"),
    Card("Espectrograma: o som como imagem",
         "Fourier sobre o sinal todo perde **quando** cada frequência ocorreu. A **STFT** (transformada de Fourier de curta duração) aplica a FFT em **janelas curtas que deslizam** no tempo e empilha os resultados: "
         "o **espectrograma** tem **tempo no eixo x, frequência no y e intensidade (dB) na cor**. É uma **imagem 2D** — por isso técnicas de imagem e **CNNs** funcionam em áudio.\n\n"
         "Trade-off: **janela longa** → boa resolução em frequência, ruim no tempo; **janela curta** → o inverso.", tipo="ideia"),
    Card("Escala mel e MFCC",
         "O ouvido humano distingue melhor frequências graves que agudas: a percepção é aproximadamente **logarítmica**. A **escala mel** reflete isso, e um banco de **filtros mel** "
         "resume o espectro em ~26–40 faixas perceptuais.\n\n"
         "Os **MFCCs** (*Mel-Frequency Cepstral Coefficients*) vêm de: espectrograma → filtros mel → **log** → **DCT**. Ficam os primeiros ~13 coeficientes, que descrevem o **formato geral do espectro** "
         "(o ‘timbre’), compactos e pouco correlacionados — ótimos como features para classificar fala e sons.", tipo="formula"),
    Card("Do sinal ao modelo",
         "Pipeline típico: **carregar** o áudio → **padronizar** a duração e normalizar o volume → calcular o **espectrograma/mel/MFCC** → **resumir** (média e desvio ao longo do tempo, ou usar a matriz inteira) → "
         "treinar um **modelo clássico** (Random Forest, SVM) ou uma **CNN** sobre o espectrograma. É exatamente o pipeline do projeto final desta trilha.", tipo="dica"),
    Card("Cuidados",
         "Garanta a **mesma taxa de amostragem** em todos os arquivos; **recorte/complete** com silêncio até a duração fixa; "
         "cuidado com **ruído de fundo** e diferenças de microfone — modelos treinados só com áudio limpo falham fora do laboratório. Data augmentation (adicionar ruído, mudar velocidade) ajuda.",
         tipo="cuidado"),
]


def _grafico_audio(x, titulo=""):
    f, t, S = audio.espectrograma(x)
    fig, (ax1, ax2) = ml.plt.subplots(1, 2, figsize=(11, 3.4))
    tt = np.arange(len(x)) / audio.SR
    ax1.plot(tt, x, color=ml.VERDE, lw=.8); ax1.set_xlabel("tempo (s)"); ax1.set_ylabel("amplitude"); ax1.set_title("Forma de onda " + titulo)
    ax2.pcolormesh(t, f, S, cmap="magma", shading="auto", vmin=S.max() - 70); ax2.set_xlabel("tempo (s)"); ax2.set_ylabel("frequência (Hz)"); ax2.set_title("Espectrograma"); ax2.grid(False)
    return fig


def lab():
    t1, t2, t3, t4 = st.tabs(["🎹 Sintetizador e espectro", "🔁 Amostragem e aliasing", "🪟 Janela do espectrograma", "👂 Mel e MFCC dos comandos"])
    with t1:
        a, b, c, d = st.columns(4)
        f1 = a.slider("Tom 1 (Hz)", 100, 3000, 440, 10, key="t215f1"); f2 = b.slider("Tom 2 (Hz)", 0, 3000, 880, 10, key="t215f2")
        mix = c.slider("Mistura do tom 2", 0.0, 1.0, 0.5, 0.05, key="t215m"); ruido = d.slider("Ruído", 0.0, 0.5, 0.02, 0.01, key="t215r")
        t = np.arange(int(audio.SR * 1.0)) / audio.SR; rng = np.random.default_rng(0)
        x = (1 - mix) * np.sin(2 * np.pi * f1 * t) + (mix * np.sin(2 * np.pi * f2 * t) if f2 > 0 else 0) + rng.normal(0, ruido, len(t)); x = x / (np.abs(x).max() + 1e-9) * .7
        st.audio(audio.wav_bytes(x), format="audio/wav")
        X = np.abs(np.fft.rfft(x * np.hanning(len(x)))); fr = np.fft.rfftfreq(len(x), 1 / audio.SR)
        fig, (ax1, ax2) = ml.plt.subplots(1, 2, figsize=(11, 3.4))
        n0 = 200; ax1.plot(t[:n0], x[:n0], color=ml.VERDE); ax1.set_title("Forma de onda (primeiros 25 ms)"); ax1.set_xlabel("tempo (s)")
        ax2.plot(fr, X / X.max(), color=ml.ROSA, lw=1.2); ax2.set_xlim(0, 3500); ax2.set_xlabel("frequência (Hz)"); ax2.set_title("Espectro (FFT): quem está presente?"); ax2.set_ylabel("intensidade relativa")
        ml.mostrar(fig)
        st.caption("Dois tons puros viram **dois picos** no espectro, nas frequências escolhidas, mesmo que a forma de onda pareça confusa. Aumente o ruído e o ‘chão’ do espectro sobe — mas os picos persistem.")
    with t2:
        a, b = st.columns(2)
        f = a.slider("Frequência do sinal (Hz)", 50, 1500, 700, 10, key="t215af"); sr = b.select_slider("Taxa de amostragem (Hz)", [400, 800, 1000, 1600, 2000, 4000, 8000], value=1600, key="t215sr")
        dur = 0.01; tf = np.linspace(0, dur, 2000); ts = np.arange(0, dur, 1 / sr)
        f_ap = abs(f - round(f / sr) * sr)
        fig, ax = ml.fig(10, 3.6)
        ax.plot(tf, np.sin(2 * np.pi * f * tf), color=ml.VERDE, lw=1.4, label=f"sinal real ({f} Hz)")
        ax.plot(ts, np.sin(2 * np.pi * f * ts), "o", color=ml.AMBAR, ms=7, label=f"amostras (sr={sr})")
        if f > sr / 2: ax.plot(tf, np.sin(2 * np.pi * f_ap * tf + (0 if f - round(f / sr) * sr >= 0 else np.pi)), color=ml.ROSA, lw=1.6, ls="--", label=f"o que a amostragem ‘vê’ (~{f_ap:.0f} Hz)")
        ax.set_xlabel("tempo (s)"); ax.legend(loc="upper right", fontsize=8); ax.set_ylim(-1.4, 1.4)
        ml.mostrar(fig)
        if f > sr / 2: st.error(f"**Aliasing!** Nyquist = {sr / 2:.0f} Hz e o sinal é de {f} Hz. Ele aparece disfarçado de **{f_ap:.0f} Hz**.")
        else: st.success(f"Tudo certo: {f} Hz está abaixo da frequência de Nyquist ({sr / 2:.0f} Hz).")
    with t3:
        a, b = st.columns(2)
        jan = a.select_slider("Janela (amostras)", [32, 64, 128, 256, 512, 1024], value=256, key="t215j"); tipo = b.selectbox("Sinal", ["Varredura (sobe)", "Dois toques", "Dois tons simultâneos"], key="t215s")
        rng = np.random.default_rng(1)
        x = {"Varredura (sobe)": audio.sintetizar("sobe", rng, .005, 1.0, 1.0), "Dois toques": audio.sintetizar("duplo", rng, .005, 1.0, 1.0),
             "Dois tons simultâneos": .5 * np.sin(2 * np.pi * 600 * np.arange(8000) / 8000) + .5 * np.sin(2 * np.pi * 700 * np.arange(8000) / 8000)}[tipo]
        f_, t_, S = audio.espectrograma(x, nperseg=jan, noverlap=int(jan * .75))
        fig, ax = ml.fig(9, 3.6); ax.pcolormesh(t_, f_, S, cmap="magma", shading="auto", vmin=S.max() - 70); ax.set_xlabel("tempo (s)"); ax.set_ylabel("frequência (Hz)"); ax.grid(False)
        ml.mostrar(fig)
        st.caption(f"Resolução em frequência ≈ {audio.SR / jan:.0f} Hz; em tempo ≈ {jan / audio.SR * 1000:.0f} ms. **Janela curta** localiza bem os toques no tempo mas borra as frequências "
                   "(os dois tons vizinhos viram um só); **janela longa** separa os tons mas borra o ‘quando’.")
    with t4:
        cmd = st.selectbox("Comando sonoro", list(audio.COMANDOS), format_func=lambda c: f"{c} — {audio.COMANDOS[c]}", key="t215cmd")
        x = audio.sintetizar(cmd, np.random.default_rng(7), 0.02, 1.0, 1.0)
        st.audio(audio.wav_bytes(x), format="audio/wav")
        M = audio.mel_espectrograma(x); C = audio.mfcc(x)
        fig, axs = ml.plt.subplots(1, 3, figsize=(12.5, 3.3))
        f_, t_, S = audio.espectrograma(x); axs[0].pcolormesh(t_, f_, S, cmap="magma", shading="auto", vmin=S.max() - 70); axs[0].set_title("Espectrograma (linear)")
        axs[1].imshow(M, origin="lower", aspect="auto", cmap="magma", vmin=M.max() - 70); axs[1].set_title("Mel-espectrograma (26 faixas)"); axs[1].set_ylabel("filtro mel")
        axs[2].imshow(C, origin="lower", aspect="auto", cmap="coolwarm"); axs[2].set_title("MFCC (13 coeficientes)"); axs[2].set_ylabel("coeficiente")
        for ax in axs: ax.grid(False)
        ml.mostrar(fig)
        st.caption("Cada comando tem uma ‘assinatura’ visual diferente. Os MFCCs resumem a forma do espectro em 13 números por instante; tirando a média e o desvio ao longo do tempo, "
                   "cada clipe vira um vetor de 26 números — pronto para o modelo (veja o projeto final).")


LESSON = Lesson(
    id="audio", trilha="t2", num=15, parte="Parte 4 · Dados não estruturados",
    titulo="Áudio: sinal, espectrograma e MFCC",
    ideia="Transformar o som em uma imagem do tempo × frequência — e depois em poucos números que um modelo entenda.",
    duracao="24 min", cards=CARDS, lab=lab, lab_titulo="Laboratório",
    quiz=[
        Q("Para amostrar sem aliasing um sinal com frequências até 4 kHz, a taxa deve ser…", ["Menor que 4 kHz", "Maior que 8 kHz", "Exatamente 4 kHz", "Qualquer"], 1, "Nyquist: mais que o dobro da maior frequência."),
        Q("O que é um espectrograma?", ["A forma de onda", "A intensidade de cada frequência ao longo do tempo (imagem 2D)", "Um filtro", "Um modelo"], 1, "Obtido pela STFT."),
        Q("Janela curta na STFT gera…", ["Boa resolução em frequência e ruim no tempo", "Boa resolução no tempo e pior em frequência", "Nenhuma mudança", "Áudio mais longo"], 1, "O trade-off tempo × frequência."),
        Q("Os MFCCs são úteis porque…", ["Dispensam o espectro", "Resumem o formato do espectro em poucos coeficientes de forma perceptual", "Aumentam a taxa de amostragem", "Removem todo ruído"], 1, "Compactos, pouco correlacionados e inspirados na audição."),
        Q("Por que tratar o espectrograma como imagem é interessante?", ["Porque áudio não pode ser analisado", "Porque permite usar CNNs e técnicas de visão", "Porque reduz a duração", "Porque elimina o ruído"], 1, "Ele é uma matriz tempo × frequência."),
    ],
    codigo='''
import numpy as np
import librosa
import matplotlib.pyplot as plt

y, sr = librosa.load("comando.wav", sr=16000)               # mesma taxa para todos os arquivos
y = librosa.util.fix_length(y, size=sr)                       # 1 s: corta ou completa com silêncio
y = y / (np.abs(y).max() + 1e-9)                              # normaliza o volume

S = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=512, hop_length=160, n_mels=40)
S_db = librosa.power_to_db(S, ref=np.max)                     # mel-espectrograma em dB
mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)            # 13 × tempo

features = np.r_[mfcc.mean(axis=1), mfcc.std(axis=1)]         # vetor de 26 números por clipe
librosa.display.specshow(S_db, sr=sr, x_axis="time", y_axis="mel"); plt.colorbar(); plt.show()
''',
)
