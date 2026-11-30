import numpy as np
import streamlit as st

from core import audio, ml
from core.lesson import Card, Lesson, Q

CARDS = [
    Card("O som é um sinal ao longo do tempo",
         "Som é variação da **pressão do ar** no tempo. Um microfone a converte em uma tensão elétrica: um **sinal de uma dimensão**, com um número (a **amplitude**) para cada instante.\n\n"
         "Três propriedades básicas: **amplitude** (volume), **frequência** (agudo ou grave, medida em Hz, ciclos por segundo) e **fase**. "
         "Uma nota pura é uma **senoide** (uma onda suave e regular). Sons reais são **somas de muitas senoides**.",
         destaque="Som digital = uma lista de números ao longo do tempo."),
    Card("Digitalizar: amostragem e quantização",
         "O computador guarda o sinal como uma lista de números tirados em intervalos regulares:\n\n"
         "- **Taxa de amostragem** (Hz): quantas amostras por segundo. 16 kHz é comum para voz e 44,1 kHz para música.\n"
         "- **Quantização:** quantos bits por amostra (16 bits = 65.536 níveis).\n\n"
         "O **teorema de Nyquist** diz que, para representar uma frequência $f$, é preciso amostrar a **mais de $2f$**. Abaixo disso ocorre o **aliasing**: a frequência “dobra” e aparece como uma falsa, mais grave.",
         tipo="formula", destaque="Taxa de amostragem maior que 2 × a maior frequência que importa."),
    Card("Tempo × frequência: a transformada de Fourier",
         "No domínio do **tempo** vemos a forma de onda. No domínio da **frequência** vemos **quais senoides** compõem o som e quanto de cada uma. "
         "A **transformada de Fourier** (FFT) faz a conversão. Uma nota pura vira **um pico**. Uma voz vira vários picos (a fundamental e seus harmônicos).", tipo="ideia"),
    Card("Espectrograma: o som como imagem",
         "A Fourier do sinal inteiro perde **quando** cada frequência ocorreu. A **STFT** (Fourier de curta duração) aplica a FFT em **janelas curtas que deslizam** no tempo e empilha os resultados. "
         "O **espectrograma** tem **tempo no eixo horizontal, frequência no vertical e intensidade (em dB, decibéis) na cor**.\n\n"
         "É uma **imagem 2D**, e por isso técnicas de imagem e **CNNs** funcionam em áudio.\n\n"
         "Trade-off: **janela longa** dá boa resolução em frequência e ruim no tempo. **Janela curta** dá o inverso.", tipo="ideia"),
    Card("Escala mel e MFCC",
         "O ouvido humano distingue melhor frequências graves que agudas, e a percepção é aproximadamente **logarítmica**. A **escala mel** reflete isso, e um conjunto de **filtros mel** "
         "resume o espectro em ~26 a 40 faixas perceptuais.\n\n"
         "Os **MFCCs** (*Mel-Frequency Cepstral Coefficients*) vêm de: espectrograma → filtros mel → logaritmo → uma transformada chamada DCT. Ficam os primeiros ~13 coeficientes, que descrevem o **formato geral do espectro** "
         "(o “timbre”). São compactos e pouco correlacionados, ótimos como características para classificar fala e sons.", tipo="formula"),
    Card("Do sinal ao modelo",
         "Pipeline típico: **carregar** o áudio → **padronizar** a duração e normalizar o volume → calcular o **espectrograma, o mel ou os MFCCs** → **resumir** (média e desvio ao longo do tempo, ou usar a matriz inteira) → "
         "treinar um **modelo clássico** (Random Forest, SVM) ou uma **CNN** sobre o espectrograma. É exatamente o pipeline do projeto final desta trilha.", tipo="dica"),
    Card("Cuidados",
         "Garanta a **mesma taxa de amostragem** em todos os arquivos. **Recorte ou complete** com silêncio até uma duração fixa. "
         "Cuidado com o **ruído de fundo** e as diferenças de microfone: modelos treinados só com áudio limpo falham fora do laboratório. Data augmentation (acrescentar ruído, mudar a velocidade) ajuda.",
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
        f1 = a.slider("Tom 1 (Hz)", 100, 3000, 440, 10, key="t215f1", help="A frequência do primeiro tom, em Hz."); f2 = b.slider("Tom 2 (Hz)", 0, 3000, 880, 10, key="t215f2", help="A frequência do segundo tom. 0 desliga.")
        mix = c.slider("Mistura do tom 2", 0.0, 1.0, 0.5, 0.05, key="t215m", help="O quanto do tom 2 entra na mistura."); ruido = d.slider("Ruído", 0.0, 0.5, 0.02, 0.01, key="t215r", help="Acrescenta chiado ao som.")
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
        f = a.slider("Frequência do sinal (Hz)", 50, 1500, 700, 10, key="t215af", help="A frequência do sinal que vai ser amostrado."); sr = b.select_slider("Taxa de amostragem (Hz)", [400, 800, 1000, 1600, 2000, 4000, 8000], value=1600, key="t215sr", help="Quantas amostras por segundo.")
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
        jan = a.select_slider("Janela (amostras)", [32, 64, 128, 256, 512, 1024], value=256, key="t215j", help="O tamanho da janela da STFT. Curta: bom no tempo. Longa: boa em frequência."); tipo = b.selectbox("Sinal", ["Varredura (sobe)", "Dois toques", "Dois tons simultâneos"], key="t215s")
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
    lab_objetivo='Quatro abas. Aperte o play nos players para ouvir os sons.\n\n- **Aba 1:** um sintetizador com dois tons puros. *Tom 1* e *Tom 2* são as frequências em Hz, *Mistura* é o peso do tom 2 e *Ruído* acrescenta chiado.\n- **Aba 2:** amostragem. *Frequência do sinal* e *Taxa de amostragem* decidem se há aliasing.\n- **Aba 3:** a janela do espectrograma. Escolha o *Sinal* e o tamanho da *Janela*.\n- **Aba 4:** sons de comandos transformados em espectrograma, mel e MFCC.',
    lab_observe='- **Aba 1:** dois tons puros viram **dois picos** no espectro, nas frequências escolhidas, mesmo que a forma de onda pareça confusa. Mais ruído levanta o “chão” do espectro, mas os picos persistem.\n- **Aba 2:** se a frequência do sinal passa da metade da taxa de amostragem (a frequência de Nyquist), aparece o **aliasing**: o sinal se disfarça de uma frequência mais grave.\n- **Aba 3:** janela curta localiza bem os toques no tempo, mas borra as frequências (os dois tons vizinhos viram um só). Janela longa separa os tons, mas borra o “quando”.\n- **Aba 4:** cada comando tem uma “assinatura” visual própria. Os MFCCs resumem o formato do espectro em 13 números por instante.',
    quiz=[
        Q("Para amostrar sem aliasing um sinal com frequências até 4 kHz, a taxa deve ser…", ["Menor que 4 kHz", "Maior que 8 kHz", "Exatamente 4 kHz", "Qualquer uma"], 1, "Nyquist: mais que o dobro da maior frequência."),
        Q("O que é um espectrograma?", ["A forma de onda", "A intensidade de cada frequência ao longo do tempo (uma imagem 2D)", "Um filtro", "Um modelo"], 1, "Obtido pela STFT."),
        Q("Janela curta na STFT gera…", ["Boa resolução em frequência e ruim no tempo", "Boa resolução no tempo e pior em frequência", "Nenhuma mudança", "Áudio mais longo"], 1, "É o trade-off tempo × frequência."),
        Q("Os MFCCs são úteis porque…", ["Dispensam o espectro", "Resumem o formato do espectro em poucos coeficientes, de forma perceptual", "Aumentam a taxa de amostragem", "Removem todo ruído"], 1,
          "São compactos, pouco correlacionados e inspirados na audição."),
        Q("Por que tratar o espectrograma como imagem é interessante?", ["Porque áudio não pode ser analisado", "Porque permite usar CNNs e técnicas de visão", "Porque reduz a duração", "Porque elimina o ruído"], 1,
          "Ele é uma matriz tempo × frequência."),
    ],
    codigo='''
import numpy as np
import librosa                                               # instale com: pip install librosa
import matplotlib.pyplot as plt

y, sr = librosa.load("comando.wav", sr=16000)               # a mesma taxa de amostragem para todos os arquivos
y = librosa.util.fix_length(y, size=sr)                       # 1 segundo: corta ou completa com silêncio
y = y / (np.abs(y).max() + 1e-9)                              # normaliza o volume

S = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=512, hop_length=160, n_mels=40)
S_db = librosa.power_to_db(S, ref=np.max)                     # mel-espectrograma em dB
mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)            # 13 coeficientes por instante de tempo

features = np.r_[mfcc.mean(axis=1), mfcc.std(axis=1)]         # média e desvio: um vetor de 26 números por clipe
librosa.display.specshow(S_db, sr=sr, x_axis="time", y_axis="mel"); plt.colorbar(); plt.show()
''',
)
