"""Áudio sintético e extração de características (espectrograma, mel, MFCC) só com numpy/scipy.

Tudo é gerado no próprio app: não há arquivos de áudio nem downloads. A taxa de amostragem é baixa (8 kHz)
para o app ficar leve; a duração padrão é 1 s, como em projetos clássicos de comandos de voz."""
from __future__ import annotations

import io
import wave

import numpy as np
from scipy import signal
from scipy.fft import dct

SR = 8000
DUR = 1.0

COMANDOS = {
    "sobe": "chiado que SOBE de tom (varredura de baixo para cima)",
    "desce": "chiado que DESCE de tom (varredura de cima para baixo)",
    "duplo": "DOIS toques curtos separados por um silêncio",
    "longo": "UM tom longo e contínuo",
    "sirene": "tons ALTERNADOS, como uma sirene",
    "chiado": "rajada de RUÍDO filtrado (tipo ‘ssshh’)",
}


def _t(dur, sr=SR):
    return np.arange(int(dur * sr)) / sr


def tom(f, dur, sr=SR):
    t = _t(dur, sr)
    env = np.minimum(1, np.minimum(t, dur - t) / 0.02)  # rampa de 20 ms para evitar cliques
    return np.sin(2 * np.pi * f * t) * env


def varredura(f0, f1, dur, sr=SR):
    t = _t(dur, sr)
    k = (f1 - f0) / dur
    fase = 2 * np.pi * (f0 * t + 0.5 * k * t ** 2)
    env = np.minimum(1, np.minimum(t, dur - t) / 0.03)
    return np.sin(fase) * env


def sintetizar(comando, rng, ruido=0.05, f_base=None, velocidade=1.0, sr=SR):
    """Gera 1 s de áudio do 'comando' com variações aleatórias (como falantes diferentes)."""
    x = np.zeros(int(DUR * sr))
    fb = f_base if f_base is not None else rng.uniform(0.8, 1.25)  # fator de ‘voz’ (agudo/grave)
    v = velocidade * rng.uniform(0.9, 1.1)
    ini = int(rng.uniform(0.02, 0.15) * sr)

    def pôr(sinal, pos):
        fim = min(len(x), pos + len(sinal))
        x[pos:fim] += sinal[: fim - pos]

    if comando == "sobe":
        pôr(varredura(350 * fb, 1500 * fb, 0.6 / v, sr), ini)
    elif comando == "desce":
        pôr(varredura(1500 * fb, 350 * fb, 0.6 / v, sr), ini)
    elif comando == "duplo":
        f = 700 * fb
        pôr(tom(f, 0.14 / v, sr), ini); pôr(tom(f, 0.14 / v, sr), ini + int(0.3 / v * sr))
    elif comando == "longo":
        pôr(tom(550 * fb, 0.7 / v, sr), ini)
    elif comando == "sirene":
        f = 500 * fb; pos = ini
        for i in range(5):
            pôr(tom(f if i % 2 == 0 else f * 1.6, 0.14 / v, sr), pos); pos += int(0.15 / v * sr)
    else:  # chiado
        n = rng.normal(size=int(0.5 / v * sr))
        b, a = signal.butter(4, [1200 * fb / (sr / 2), 3200 * fb / (sr / 2)], btype="band")
        r = signal.lfilter(b, a, n); r /= (np.abs(r).max() + 1e-9)
        env = np.minimum(1, np.minimum(np.arange(len(r)), len(r) - np.arange(len(r))) / (0.03 * sr))
        pôr(r * env, ini)
    x = x / (np.abs(x).max() + 1e-9) * 0.7
    return x + rng.normal(0, ruido, len(x))


def wav_bytes(x, sr=SR):
    y = np.clip(x, -1, 1)
    pcm = (y * 32767).astype("<i2").tobytes()
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr); w.writeframes(pcm)
    return buf.getvalue()


def espectrograma(x, sr=SR, nperseg=256, noverlap=192):
    f, t, S = signal.spectrogram(x, sr, nperseg=nperseg, noverlap=noverlap, window="hann")
    return f, t, 10 * np.log10(S + 1e-10)


def _hz2mel(f):
    return 2595 * np.log10(1 + f / 700)


def _mel2hz(m):
    return 700 * (10 ** (m / 2595) - 1)


def banco_mel(n_mels, n_fft, sr):
    pts = _mel2hz(np.linspace(_hz2mel(0), _hz2mel(sr / 2), n_mels + 2))
    bins = np.floor((n_fft + 1) * pts / sr).astype(int)
    fb = np.zeros((n_mels, n_fft // 2 + 1))
    for m in range(1, n_mels + 1):
        a, b, c = bins[m - 1], bins[m], bins[m + 1]
        for k in range(a, b):
            fb[m - 1, k] = (k - a) / max(b - a, 1)
        for k in range(b, c):
            fb[m - 1, k] = (c - k) / max(c - b, 1)
    return fb


def mel_espectrograma(x, sr=SR, n_fft=256, hop=128, n_mels=26):
    f, t, S = signal.spectrogram(x, sr, nperseg=n_fft, noverlap=n_fft - hop, window="hann", mode="psd")
    M = banco_mel(n_mels, n_fft, sr) @ S
    return 10 * np.log10(M + 1e-10)


def mfcc(x, sr=SR, n_mfcc=13, n_fft=256, hop=128, n_mels=26):
    M = mel_espectrograma(x, sr, n_fft, hop, n_mels)
    return dct(M, type=2, axis=0, norm="ortho")[:n_mfcc]


def caracteristicas(x, sr=SR):
    """Vetor de características por clipe: média e desvio dos MFCC + estatísticas espectrais simples."""
    C = mfcc(x, sr)
    f, t, S = signal.spectrogram(x, sr, nperseg=256, noverlap=192)
    P = S / (S.sum(0, keepdims=True) + 1e-12)
    centroide = (f[:, None] * P).sum(0)
    energia = np.log(S.sum(0) + 1e-12)
    ativo = energia > (energia.max() - 3.0)           # frames com energia perto do máximo (descarta silêncio/ruído de fundo)
    delta = np.polyfit(np.arange(ativo.sum()), centroide[ativo], 1)[0] if ativo.sum() > 2 else 0.0  # inclinação do tom
    return np.r_[C.mean(1), C.std(1), centroide[ativo].mean() if ativo.any() else 0, centroide[ativo].std() if ativo.any() else 0,
                 delta, ativo.mean(), energia.std()]
