"""Laboratório da parada 1 ("O que é Machine Learning").

Ideia central: o que define o TIPO de problema é a pergunta e a coluna de resposta, não o algoritmo.
Os MESMOS 150 alunos (inventados) viram três tipos de problema:
  · Regressão     — a resposta é um NÚMERO (a nota);
  · Classificação — a resposta é uma CATEGORIA (passou / reprovou);
  · Agrupamento   — não há resposta: o computador procura grupos.
Um quarto exemplo (robô e tesouro) mostra o aprendizado por reforço (só recompensas).
Tudo é simulado e determinístico (mesmos números a cada visita).
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from sklearn.cluster import KMeans
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from core import ml

K = "t101_"  # prefixo das chaves do st.session_state deste laboratório
VERDE, AMBAR, ROSA, AZUL = ml.VERDE, ml.AMBAR, ml.ROSA, ml.AZUL
TINTA, FUNDO = "#1d2b2a", ml.FUNDO
CORES_GRUPOS = [AZUL, ROSA, "#7c3aed", "#4d7c0f", "#475569"]
NS = [5, 10, 20, 40, 80, 110]  # quantos alunos o computador "já conhece"
LIMITE = 6.0  # nota mínima para passar


def br(x, casas: int = 1) -> str:
    """Número com vírgula decimal (padrão brasileiro)."""
    return f"{x:.{casas}f}".replace(".", ",")


def sinal(x: float, casas: int = 1) -> str:
    return f"+ {br(abs(x), casas)}" if x >= 0 else f"− {br(abs(x), casas)}"


# ================================================================== dados (inventados, sempre iguais)
PERFIS = [  # (quantos, estudo médio, desvio, sono médio, desvio)
    (40, 15.0, 2.3, 7.2, .55),  # estudam muito e dormem bem
    (38, 5.5, 2.0, 7.9, .50),   # estudam pouco, dormem bem
    (34, 14.0, 2.6, 5.0, .60),  # estudam muito e dormem pouco
    (38, 3.5, 1.6, 6.0, .70),   # estudam pouquíssimo
]


@st.cache_data(show_spinner=False)
def alunos() -> pd.DataFrame:
    r = np.random.default_rng(21)
    est, sono = [], []
    for n, me, de, ms, ds in PERFIS:
        est += list(np.clip(r.normal(me, de, n), .5, 20))
        sono += list(np.clip(r.normal(ms, ds, n), 3.8, 9.5))
    est, sono = np.array(est), np.array(sono)
    nota = np.clip(2.4 + .30 * est + .45 * (sono - 6) + r.normal(0, .55, len(est)), 0, 10)
    df = pd.DataFrame({"estudo": est.round(1), "sono": sono.round(1), "nota": nota.round(1)})
    df["passou"] = df["nota"] >= LIMITE
    return df


@st.cache_data(show_spinner=False)
def ordem_treino() -> tuple[list[int], list[int]]:
    """(ordem em que o computador 'conhece' os alunos, alunos de teste que ele nunca vê). Alterna quem passou e quem reprovou."""
    df = alunos()
    idx = np.random.default_rng(3).permutation(len(df))
    teste, pool = idx[:40], idx[40:]
    passou = [int(i) for i in pool if df["passou"].iat[i]]
    reprov = [int(i) for i in pool if not df["passou"].iat[i]]
    ordem: list[int] = []
    for a, b in itertools.zip_longest(reprov, passou):
        if a is not None:
            ordem.append(a)
        if b is not None:
            ordem.append(b)
    return ordem, [int(i) for i in teste]


@st.cache_resource(show_spinner=False)
def _reta(n: int):
    df, i = alunos(), ordem_treino()[0][:n]
    return LinearRegression().fit(df[["estudo"]].values[i], df["nota"].values[i])


@st.cache_resource(show_spinner=False)
def _divisa(n: int):
    df, i = alunos(), ordem_treino()[0][:n]
    return make_pipeline(StandardScaler(), LogisticRegression()).fit(df[["estudo", "sono"]].values[i], df["passou"].values[i])


@st.cache_data(show_spinner=False)
def _grupos(k: int) -> np.ndarray:
    """Rótulo de grupo (0..k-1) de cada aluno, numerado de quem estuda menos para quem estuda mais."""
    df = alunos()
    if k == 1:
        return np.zeros(len(df), int)
    z = StandardScaler().fit_transform(df[["estudo", "sono"]].values)
    rot = KMeans(k, n_init=10, random_state=0).fit_predict(z)
    medias = [df["estudo"].values[rot == g].mean() for g in range(k)]
    novo = np.empty(k, int)
    novo[np.argsort(medias)] = np.arange(k)
    return novo[rot]


# ================================================================== o robô e o tesouro (aprendizado por reforço)
N = 5
INICIO, TESOURO = (4, 0), (0, 4)
BURACOS = {(2, 1), (2, 2), (2, 3)}
ACOES = [(-1, 0), (1, 0), (0, -1), (0, 1)]  # cima, baixo, esquerda, direita
TENTATIVAS = [0, 2, 5, 10, 20, 40, 100, 300]
LIVRES = [(r, c) for r in range(N) for c in range(N) if (r, c) not in BURACOS and (r, c) != TESOURO]


def _passo(s, a):
    r, c = s
    nr, nc = r + ACOES[a][0], c + ACOES[a][1]
    if not (0 <= nr < N and 0 <= nc < N):
        nr, nc = r, c
    ns = (nr, nc)
    if ns == TESOURO:
        return ns, 10.0, True
    if ns in BURACOS:
        return ns, -10.0, True
    return ns, -1.0, False


def _gabarito():
    """O melhor valor de cada ação em cada casa (iteração de valor). Só serve para dizer se a seta do robô está certa."""
    Qs = np.zeros((N, N, 4))
    for _ in range(100):
        novo = Qs.copy()
        for s in LIVRES:
            for a in range(4):
                ns, rec, fim = _passo(s, a)
                novo[s][a] = rec + (0 if fim else .9 * Qs[ns].max())
        Qs = novo
    return Qs


def _avaliar(Q, Qs):
    """O que o robô sabe agora: quais setas estão certas e o que acontece se ele seguir as setas desde o início."""
    sabe = [s for s in LIVRES if Q[s].any()]
    certas = {s for s in sabe if Qs[s][int(np.argmax(Q[s]))] >= Qs[s].max() - 1e-9}
    s, cam, fim = INICIO, [INICIO], "sem conhecimento" if not Q[INICIO].any() else "não chegou"
    if Q[INICIO].any():
        for _ in range(14):
            s, _rec, acabou = _passo(s, int(np.argmax(Q[s])))
            cam.append(s)
            if acabou:
                fim = "tesouro" if s == TESOURO else "buraco"
                break
            if cam.count(s) > 2:
                fim = "círculos"
                break
    return dict(certas=certas, caminho=cam, fim=fim, passos=len(cam) - 1)


@st.cache_data(show_spinner=False)
def _robo():
    rng = np.random.default_rng(0)
    Q = np.zeros((N, N, 4))
    snaps = {0: Q.copy()}
    for e in range(1, max(TENTATIVAS) + 1):
        # metade das tentativas começa numa casa qualquer: assim ele conhece o mapa todo, não só o caminho principal
        s = INICIO if rng.random() > .5 else LIVRES[int(rng.integers(len(LIVRES)))]
        for _ in range(60):
            if rng.random() < .3:
                a = int(rng.integers(4))
            else:
                q = Q[s]
                a = int(rng.choice(np.flatnonzero(q == q.max())))
            ns, rec, fim = _passo(s, a)
            Q[s][a] += rec + (0 if fim else .9 * Q[ns].max()) - Q[s][a]
            s = ns
            if fim:
                break
        if e in TENTATIVAS:
            snaps[e] = Q.copy()
    Qs = _gabarito()
    return snaps, {e: _avaliar(q, Qs) for e, q in snaps.items()}


def _fig(largura: float, altura: float):
    """Figura nova sem o estado global do pyplot (seguro com várias pessoas usando o app ao mesmo tempo)."""
    f = Figure(figsize=(largura, altura))
    return f, f.subplots()


def _mostrar(f):
    with st.container(key=K + "graf"):
        st.pyplot(f, clear_figure=True, width="stretch")


# ================================================================== peças de HTML (tabela de papéis, resultado, passos)
_CHIPS = {
    "feat": ("feature", "azul", "feature = característica: o que já sabemos de cada exemplo"),
    "alvo": ("target · resposta", "", "target = a resposta que queremos que o computador preveja"),
    "off": ("não usada", "cinza", "esta coluna existe, mas não é usada nesta tarefa"),
    "nao": ("sem resposta", "ambar", "nesta situação NÃO temos a coluna de resposta"),
    "rec": ("recompensa", "ambar", "os pontos que o robô ganha ou perde"),
}


def _tabela(colunas, linhas) -> str:
    """colunas: [(título, subtítulo, papel)]; linhas: listas de texto. papel: feat | alvo | off | nao | rec."""
    cab = "".join(
        f'<th class="c-{p}">{t}<small>{s}</small><span class="chip {_CHIPS[p][1]}" title="{_CHIPS[p][2]}">{_CHIPS[p][0]}</span></th>'
        for t, s, p in colunas)
    corpo = ""
    for lin in linhas:
        corpo += "<tr>" + "".join(
            f'<td class="c-{p}">{"?" if p == "nao" else v}</td>' for (t, s, p), v in zip(colunas, lin)) + "</tr>"
    return f'<table class="tab-ml"><thead><tr>{cab}</tr></thead><tbody>{corpo}</tbody></table>'


def _tabela_alunos(idx, papeis: dict[str, str]) -> str:
    df = alunos()
    cols = [("Estudo", "horas por semana", papeis["estudo"]), ("Sono", "horas por noite", papeis["sono"]),
            ("Nota", "na prova (0 a 10)", papeis["nota"]), ("Passou?", f"nota ≥ {LIMITE:.0f}", papeis["passou"])]
    linhas = []
    for i in idx:
        l = df.iloc[i]
        linhas.append([f"{l['estudo']:.0f} h", f"{br(l['sono'])} h", br(l["nota"]),
                       '<span class="ok">✔ passou</span>' if l["passou"] else '<span class="nao-ok">✘ reprovou</span>'])
    return _tabela(cols, linhas)


def _pergunta(texto: str, detalhe: str = "") -> str:
    return f'<div class="pergunta">{texto}' + (f"<small>{detalhe}</small>" if detalhe else "") + "</div>"


def _resultado(titulo: str, valor: str, sub: str, alerta: bool = False, barra: str = "") -> str:
    return (f'<div class="res{" alerta" if alerta else ""}"><div class="res-t">{titulo}</div><div class="res-v">{valor}</div>'
            f'<div class="res-s">{sub}</div>{barra}</div>')


def _passos(recebe: str, aprende: str, devolve: str):
    st.markdown(f'<ol class="passos"><li><b>Recebe</b> {recebe}</li><li><b>Aprende</b> {aprende}</li>'
                f'<li><b>Devolve</b> {devolve}</li></ol>', unsafe_allow_html=True)


def _experimente(itens: list[str]):
    with st.container(border=True):
        st.markdown("**👉 Experimente**\n\n" + "\n".join(f"- {i}" for i in itens))


# ================================================================== gráficos
def _legenda_abaixo(ax, ncol=2):
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.24), ncol=ncol, frameon=False, fontsize=8.8, handletextpad=.4, columnspacing=1.3)


def _fig_numero(df, vistos, m, h, pred):
    f, ax = _fig(5.4, 3.5)
    mask = np.zeros(len(df), bool)
    mask[vistos] = True
    ax.scatter(df["estudo"][~mask], df["nota"][~mask], s=26, color="#b9ad92", alpha=.55, edgecolor="none", zorder=2,
               label="alunos que ele ainda não viu")
    ax.scatter(df["estudo"][mask], df["nota"][mask], s=44, color=VERDE, edgecolor="white", linewidth=.9, zorder=3,
               label=f"alunos que ele conhece ({int(mask.sum())})")
    xs = np.array([0.0, 20.0])
    ax.plot(xs, m.predict(xs[:, None]), color=AMBAR, lw=3.2, zorder=4, label="regra descoberta (a reta)")
    for xs_, ys_ in (([h, h], [0, pred]), ([0, h], [pred, pred])):
        ax.plot(xs_, ys_, ls=(0, (4, 3)), color=TINTA, lw=1.3, zorder=5)
    ax.scatter([h], [pred], s=260, marker="*", color=ROSA, edgecolor="white", linewidth=1.3, zorder=7, label="aluno novo")
    lado = (-64, 14) if h > 14 else (12, -26)
    ax.annotate(f"nota {br(pred)}", (h, pred), xytext=lado, textcoords="offset points", fontsize=10.5, fontweight="bold", color=ROSA,
                bbox=dict(boxstyle="round,pad=.28", fc="white", ec=ROSA, lw=1.1), zorder=8)
    ax.set_xlim(0, 20.3)
    ax.set_ylim(0, 10.3)
    ax.set_xlabel("Horas de estudo por semana  (sabemos antes da prova)")
    ax.set_ylabel("Nota na prova  (a resposta)")
    _legenda_abaixo(ax)
    return f


def _fig_categoria(df, vistos, m, est, sono, passa):
    f, ax = _fig(5.4, 3.8)
    gx, gy = np.meshgrid(np.linspace(0, 20, 240), np.linspace(3.5, 9.5, 180))
    P = m.predict_proba(np.c_[gx.ravel(), gy.ravel()])[:, 1].reshape(gx.shape)
    cmap = LinearSegmentedColormap.from_list("ps", [AMBAR, FUNDO, VERDE])
    ax.imshow(P, extent=(0, 20, 3.5, 9.5), origin="lower", cmap=cmap, vmin=0, vmax=1, alpha=.42, aspect="auto",
              interpolation="bilinear", zorder=0)
    ax.contour(gx, gy, P, levels=[.5], colors=TINTA, linewidths=2, linestyles=[(0, (5, 3))], zorder=1)
    mask = np.zeros(len(df), bool)
    mask[vistos] = True
    for ok, cor, mk in ((True, VERDE, "o"), (False, AMBAR, "^")):
        sel = (df["passou"].values == ok)
        ax.scatter(df["estudo"][sel & ~mask], df["sono"][sel & ~mask], s=22, marker=mk, color=cor, alpha=.28, edgecolor="none", zorder=2)
        ax.scatter(df["estudo"][sel & mask], df["sono"][sel & mask], s=48, marker=mk, color=cor, edgecolor="white", linewidth=.9, zorder=3)
    ax.scatter([est], [sono], s=340, marker="*", color=VERDE if passa else AMBAR, edgecolor=TINTA, linewidth=1.6, zorder=8)
    ax.annotate("aluno novo", (est, sono), xytext=(14, 12) if est < 14 else (-84, 12), textcoords="offset points", fontsize=10,
                fontweight="bold", color=TINTA, bbox=dict(boxstyle="round,pad=.25", fc="white", ec=TINTA, lw=1), zorder=9)
    ax.set_xlim(0, 20)
    ax.set_ylim(3.5, 9.5)
    ax.grid(False)
    ax.set_xlabel("Horas de estudo por semana")
    ax.set_ylabel("Horas de sono por noite")
    leg = [Line2D([], [], marker="o", ls="", color=VERDE, markeredgecolor="white", ms=8, label="passou"),
           Line2D([], [], marker="^", ls="", color=AMBAR, markeredgecolor="white", ms=8, label="reprovou"),
           Line2D([], [], marker="*", ls="", color=VERDE if passa else AMBAR, markeredgecolor=TINTA, ms=13, label="aluno novo"),
           Line2D([], [], ls=(0, (5, 3)), color=TINTA, lw=2, label="a divisa que o computador aprendeu")]
    ax.legend(handles=leg, loc="upper center", bbox_to_anchor=(.5, -.2), ncol=2, frameon=False, fontsize=8.8, handletextpad=.4, columnspacing=1.3)
    return f


def _fig_grupos(df, rot, k, revelar):
    f, ax = _fig(5.4, 3.6)
    ax.set_xlim(0, 20)
    ax.set_ylim(3.5, 9.5)
    ax.grid(False)
    for g in range(k):
        sel = rot == g
        cor = "#9aa39e" if k == 1 else CORES_GRUPOS[g]
        if revelar:
            for ok, mk in ((True, "o"), (False, "^")):
                s2 = sel & (df["passou"].values == ok)
                ax.scatter(df["estudo"][s2], df["sono"][s2], s=46, marker=mk, color=cor, edgecolor="white", linewidth=.8, zorder=3)
        else:
            ax.scatter(df["estudo"][sel], df["sono"][sel], s=46, color=cor, edgecolor="white", linewidth=.8, zorder=3)
        if k > 1:
            cx, cy = df["estudo"][sel].mean(), df["sono"][sel].mean()
            ax.scatter([cx], [cy], s=480, color="white", edgecolor=cor, linewidth=2.6, zorder=6)
            ax.text(cx, cy, str(g + 1), ha="center", va="center", fontsize=12, fontweight="bold", color=cor, zorder=7)
    ax.set_xlabel("Horas de estudo por semana")
    ax.set_ylabel("Horas de sono por noite")
    if revelar:
        leg = [Line2D([], [], marker="o", ls="", color="#6b7570", ms=8, label="passou"),
               Line2D([], [], marker="^", ls="", color="#6b7570", ms=8, label="reprovou")]
        ax.legend(handles=leg, loc="upper center", bbox_to_anchor=(.5, -.2), ncol=2, frameon=False, fontsize=8.8)
    return f


def _mistura(c1, c2, t):
    a = np.array([int(c1[i:i + 2], 16) for i in (1, 3, 5)])
    b = np.array([int(c2[i:i + 2], 16) for i in (1, 3, 5)])
    return "#" + "".join(f"{int(round(v)):02x}" for v in a + (b - a) * t)


def _fig_robo(Q, av, ep):
    f, ax = _fig(4.5, 4.4)
    ax.set_xlim(-.5, 4.5)
    ax.set_ylim(4.5, -.5)
    ax.set_aspect("equal")
    ax.axis("off")
    V = Q.max(axis=2)
    for r in range(N):
        for c in range(N):
            cor = FUNDO
            if (r, c) == TESOURO:
                cor = VERDE
            elif (r, c) in BURACOS:
                cor = ROSA
            elif Q[r, c].any():
                v = float(np.clip(V[r, c] / 10, -1, 1))
                cor = _mistura("#fffdf8", "#bfe6df", v) if v >= 0 else _mistura("#fffdf8", "#f7c9dc", -v)
            ax.add_patch(Rectangle((c - .5, r - .5), 1, 1, fc=cor, ec="#cfc6ae", lw=1.3, zorder=1))
    ax.text(TESOURO[1], TESOURO[0], "tesouro\n+10", ha="center", va="center", color="white", fontsize=9.4, fontweight="bold", zorder=4)
    for (r, c) in sorted(BURACOS):
        ax.text(c, r, "buraco\n−10", ha="center", va="center", color="white", fontsize=9, fontweight="bold", zorder=4)
    ys, xs = zip(*av["caminho"])
    if ep:
        ax.plot(xs, ys, color=AMBAR, lw=13, alpha=.38, solid_capstyle="round", solid_joinstyle="round", zorder=2)
    for r in range(N):
        for c in range(N):
            if (r, c) in BURACOS or (r, c) == TESOURO or not Q[r, c].any():
                continue
            dr, dc = ACOES[int(np.argmax(Q[r, c]))]
            certa = (r, c) in av["certas"]
            ax.annotate("", xy=(c + .31 * dc, r + .31 * dr), xytext=(c - .31 * dc, r - .31 * dr),
                        arrowprops=dict(arrowstyle="-|>", color=TINTA if certa else "#e08fb0", lw=2.1 if certa else 1.7, mutation_scale=15), zorder=3)
    ax.scatter([INICIO[1]], [INICIO[0] + .3], s=210, color=AMBAR, edgecolor="white", linewidth=1.5, zorder=6)
    ax.text(INICIO[1], INICIO[0] + .3, "R", ha="center", va="center", fontsize=9, fontweight="bold", color="white", zorder=7)
    ax.text(INICIO[1] - .44, INICIO[0] - .36, "início", fontsize=8.2, color="#4b5754", va="center", zorder=7)
    return f


# ================================================================== o mapa dos tipos
TIPOS = {
    "num": dict(nome="Regressão", frase="a resposta é um <b>número</b>", fam=("Com resposta", "supervisionado")),
    "cat": dict(nome="Classificação", frase="a resposta é uma <b>categoria</b>", fam=("Com resposta", "supervisionado")),
    "grp": dict(nome="Agrupamento (clusterização)", frase="<b>não há</b> resposta pronta", fam=("Sem resposta", "não supervisionado")),
    "rec": dict(nome="Aprendizado por reforço", frase="só há <b>recompensas</b>", fam=("Só recompensas", "por reforço")),
}


FAMILIAS = {"sim": "Sim, com resposta", "nao": "Não, sem resposta", "rec": "Só recompensas"}
SUBTIPOS = {"num": "🔢 Um número", "cat": "🏷️ Uma categoria"}


def _fixa(chave: str):
    """Impede o seletor de ficar sem nada marcado (clicar de novo na opção marcada desmarcaria)."""
    if st.session_state.get(chave) is None:
        st.session_state[chave] = st.session_state.get(chave + "_ult")
    else:
        st.session_state[chave + "_ult"] = st.session_state[chave]


def _tipo_atual() -> str:
    fam = st.session_state[K + "fam"]
    return st.session_state[K + "sub"] if fam == "sim" else ("grp" if fam == "nao" else "rec")


def _mapa():
    """Duas perguntas encadeadas: é o próprio caminho da árvore dos tipos de aprendizado."""
    st.caption("Escolha o tipo de problema, mexa nos controles e veja o computador aprender. Os dados são inventados: 150 alunos de uma turma imaginária.")
    st.markdown('<div class="passo-mapa"><b>1.</b> Os exemplos vêm com a resposta?</div>', unsafe_allow_html=True)
    st.segmented_control("Os exemplos vêm com a resposta?", list(FAMILIAS), format_func=FAMILIAS.get, key=K + "fam",
                         on_change=_fixa, args=(K + "fam",), label_visibility="collapsed")
    if st.session_state[K + "fam"] == "sim":
        st.markdown('<div class="passo-mapa"><b>2.</b> A resposta é…</div>', unsafe_allow_html=True)
        st.segmented_control("A resposta é", list(SUBTIPOS), format_func=SUBTIPOS.get, key=K + "sub",
                             on_change=_fixa, args=(K + "sub",), label_visibility="collapsed")
    t = TIPOS[_tipo_atual()]
    st.markdown(f'<div class="voce-esta">Você está em: <b>aprendizado {t["fam"][1]}</b> → {t["frase"]} → <b>{t["nome"]}</b></div>',
                unsafe_allow_html=True)


# ================================================================== os quatro experimentos
def _exp_numero():
    df = alunos()
    ordem, teste = ordem_treino()
    h, n = st.session_state[K + "h"], st.session_state[K + "n"]
    m = _reta(n)
    pred = float(np.clip(m.predict([[h]])[0], 0, 10))
    st.markdown(_pergunta(f"Quanto um aluno vai tirar na prova se estudar <b>{h} horas</b> por semana?",
                          "Antes da prova só sabemos quanto cada aluno estudou. A nota só aparece depois."), unsafe_allow_html=True)
    st.markdown(_tabela_alunos(ordem[:4], {"estudo": "feat", "sono": "off", "nota": "alvo", "passou": "off"}), unsafe_allow_html=True)
    st.markdown('<div class="legenda-tab">Cada linha é um aluno que o computador <b>já conhece</b>. Aqui a <b>resposta</b> '
                '(coluna verde) é a <b>nota</b>: um <b>número</b>. Para caber num gráfico, usamos só as horas de estudo.</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    c1.slider("Horas de estudo do aluno novo (por semana)", 0, 20, key=K + "h", format="%d h")
    c2.select_slider("Quantos alunos o computador já conhece", NS, key=K + "n")
    mae = float(np.abs(m.predict(df[["estudo"]].values[teste]) - df["nota"].values[teste]).mean())
    st.markdown(_resultado("🎯 Previsão do computador", f"Nota {br(pred)}",
                           f"para um aluno que estuda <b>{h} h</b> por semana · a resposta é um <b>número</b>"), unsafe_allow_html=True)
    _mostrar(_fig_numero(df, ordem[:n], m, h, pred))
    a, b = float(m.coef_[0]), float(m.intercept_)
    _passos(f"<b>{n} alunos</b>, cada um com as horas de estudo <b>e a nota que tirou</b>.",
            f"uma regra que liga as duas: <b>nota ≈ {br(a, 2)} × horas {sinal(b)}</b> (a reta laranja). Em outras palavras: cada hora de "
            f"estudo a mais vale cerca de <b>{br(a, 2)}</b> ponto na nota.",
            f"para o aluno novo, aplica a regra e responde <b>{br(pred)}</b>: um <b>número</b>. Em {len(teste)} alunos que nunca viu, "
            f"o erro típico é de <b>±{br(mae)}</b> ponto.")
    _experimente([
        "Arraste as **horas de estudo** de 0 a 20: a previsão muda aos poucos, porque a resposta é um **número**.",
        "Baixe **quantos alunos o computador conhece** para 5 e vá subindo até 110: a reta vai se ajeitando conforme ele vê mais exemplos.",
        "Olhe os pontos cinza (alunos que ele ainda não viu): a reta passa perto da maioria, mas **nunca de todos**. Todo modelo erra um pouco.",
    ])


_EXEMPLOS = [("🎓 Estuda muito e dorme bem", 16, 7.5), ("😴 Quase não estuda", 3, 6.5),
             ("🌙 Estuda muito, dorme pouco", 14, 4.5), ("🤔 No meio do caminho", 9, 6.5)]


def _aplicar_exemplo():
    i = st.session_state.get(K + "pre")
    if i is not None:
        st.session_state[K + "ch"], st.session_state[K + "cs"] = _EXEMPLOS[i][1], _EXEMPLOS[i][2]


def _limpar_exemplo():
    st.session_state[K + "pre"] = None


def _exp_categoria():
    df = alunos()
    ordem, teste = ordem_treino()
    est, sono, n = st.session_state[K + "ch"], st.session_state[K + "cs"], st.session_state[K + "n"]
    m = _divisa(n)
    p = float(m.predict_proba([[est, sono]])[0, 1])
    passa = p >= .5
    certeza = p if passa else 1 - p
    st.markdown(_pergunta(f"Um aluno estuda <b>{est} h</b> por semana e dorme <b>{br(sono)} h</b> por noite. Ele vai <b>passar</b> ou <b>reprovar</b>?",
                          "Antes da prova sabemos o estudo e o sono. Se passou ou não, só depois."), unsafe_allow_html=True)
    st.markdown(_tabela_alunos(ordem[:4], {"estudo": "feat", "sono": "feat", "nota": "off", "passou": "alvo"}), unsafe_allow_html=True)
    st.markdown('<div class="legenda-tab">Agora a <b>resposta</b> (coluna verde) é <b>passou ou reprovou</b>: uma <b>categoria</b>, '
                'não um número. A nota fica de fora (ela já entregaria a resposta).</div>', unsafe_allow_html=True)
    st.markdown("**Escolha um aluno novo.** Clique num exemplo pronto ou ajuste os controles:")
    st.pills("Exemplos prontos", list(range(len(_EXEMPLOS))), format_func=lambda i: _EXEMPLOS[i][0], key=K + "pre",
             on_change=_aplicar_exemplo, label_visibility="collapsed")
    c1, c2 = st.columns(2)
    c1.slider("Horas de estudo (por semana)", 0, 20, key=K + "ch", on_change=_limpar_exemplo, format="%d h")
    c2.select_slider("Horas de sono (por noite)", [x / 2 for x in range(8, 20)], key=K + "cs", on_change=_limpar_exemplo,
                     format_func=lambda v: f"{br(v)} h")
    st.select_slider("Quantos alunos o computador já conhece", NS, key=K + "n")
    duvida = .35 <= p <= .65
    verde = int(round(p * 100))
    barra = (f'<div class="barra-prob"><i style="width:{p * 100:.1f}%;background:{VERDE}"></i><i style="width:{(1 - p) * 100:.1f}%;background:{AMBAR}"></i></div>'
             f'<div class="res-s" style="margin-top:.25rem">Passa {verde}% · Reprova {100 - verde}%</div>')
    st.markdown(_resultado("🎯 Resposta do computador", "✅ Passa" if passa else "❌ Reprova",
                           (f"<b>{int(round(certeza * 100))}% de certeza</b> · a resposta é uma <b>categoria</b>"
                            + (" · 😕 aqui ele fica em dúvida" if duvida else "")), alerta=duvida or not passa, barra=barra), unsafe_allow_html=True)
    _mostrar(_fig_categoria(df, ordem[:n], m, est, sono, passa))
    st.caption("Fundo verde: o computador diria “passa”. Fundo laranja: “reprova”. Quanto mais claro o fundo, mais dúvida.")
    X, y = df[["estudo", "sono"]].values[teste], df["passou"].values[teste]
    acertos = int((m.predict(X) == y).sum())
    _passos(f"<b>{n} alunos</b>, cada um com estudo, sono <b>e se passou</b>.",
            "onde fica a <b>divisa</b> (a linha tracejada): de um lado, quem costuma passar; do outro, quem costuma reprovar.",
            f"para o aluno novo, vê de que lado da linha ele cai e responde <b>{'passa' if passa else 'reprova'}</b>: uma <b>categoria</b>, "
            f"com <b>{int(round(certeza * 100))}%</b> de certeza. Em {len(teste)} alunos que nunca viu, acertou <b>{acertos}</b> "
            f"({int(round(acertos / len(teste) * 100))}%).")
    _experimente([
        "Clique nos **exemplos prontos** e veja a resposta mudar de lado da linha.",
        "Leve o aluno novo para **perto da linha tracejada**: a certeza cai para perto de 50%. É onde o computador fica em dúvida.",
        "Baixe **quantos alunos ele conhece** para 5: a linha fica mal posicionada e a certeza oscila. Com mais exemplos, ela se firma.",
    ])


def _descreve(estudo: float, sono: float) -> str:
    e = "estuda muito" if estudo >= 11 else ("estuda pouco" if estudo < 7 else "estuda um pouco")
    s = "dorme pouco" if sono < 5.8 else ("dorme bem" if sono >= 7 else "dorme o normal")
    return f"{e} · {s}"


def _exp_grupos():
    df = alunos()
    ordem, _ = ordem_treino()
    k, rev = st.session_state[K + "k"], st.session_state[K + "rev"]
    rot = _grupos(k)
    st.markdown(_pergunta("Se ninguém disse quem é quem, o computador consegue achar <b>grupos de alunos parecidos</b>?",
                          "Aqui não existe coluna de resposta: nem a nota, nem se passou. Só o estudo e o sono."), unsafe_allow_html=True)
    st.markdown(_tabela_alunos(ordem[:4], {"estudo": "feat", "sono": "feat", "nota": "nao", "passou": "nao"}), unsafe_allow_html=True)
    st.markdown('<div class="legenda-tab">Sem <b>resposta</b> para conferir, o computador só mede <b>o quanto os alunos se parecem</b> '
                'e junta os parecidos.</div>', unsafe_allow_html=True)
    c1, c2 = st.columns([1.2, 1])
    c1.radio("Quantos grupos o computador deve procurar?", [1, 2, 3, 4, 5], horizontal=True, key=K + "k")
    c2.toggle("👁️ Revelar quem passou (ele não via isso)", key=K + "rev")
    if k == 1:
        st.markdown(_resultado("🎯 O que o computador fez", "Ainda sem grupos",
                               "com 1 só grupo, todos os alunos ficam juntos. Aumente o número de grupos."), unsafe_allow_html=True)
    else:
        st.markdown(_resultado("🎯 O que o computador fez", f"{k} grupos",
                               "juntou os alunos <b>parecidos</b> em estudo e sono, sem saber nota nenhuma"), unsafe_allow_html=True)
    _mostrar(_fig_grupos(df, rot, k, rev))
    if k > 1:
        cab = '<th>Grupo</th><th>Alunos</th><th>Estudo médio</th><th>Sono médio</th><th>Como eu descreveria</th>' + ("<th>Passaram</th>" if rev else "")
        linhas, taxas = "", []
        for g in range(k):
            sel = rot == g
            est_m, sono_m, taxa = df["estudo"][sel].mean(), df["sono"][sel].mean(), df["passou"][sel].mean()
            taxas.append(taxa)
            linhas += (f'<tr><td><span class="dot" style="background:{CORES_GRUPOS[g]}">{g + 1}</span></td><td>{int(sel.sum())}</td>'
                       f'<td>{br(est_m)} h</td><td>{br(sono_m)} h</td><td>{_descreve(est_m, sono_m)}</td>'
                       + (f'<td class="c-alvo">{int(round(taxa * 100))}%</td>' if rev else "") + "</tr>")
        st.markdown(f'<table class="tab-ml"><thead><tr>{cab}</tr></thead><tbody>{linhas}</tbody></table>'
                    '<div class="nota-grupo">A coluna “Como eu descreveria” é <b>minha</b> interpretação. O computador só numerou os grupos.</div>',
                    unsafe_allow_html=True)
        if rev:
            st.info(f"Repare: o computador **nunca viu a nota**, mas o grupo {int(np.argmax(taxas)) + 1} tem **{int(round(max(taxas) * 100))}%** "
                    f"de aprovação e o grupo {int(np.argmin(taxas)) + 1} só **{int(round(min(taxas) * 100))}%**. "
                    "Grupos descobertos sem resposta podem ser muito úteis.")
    _passos("<b>150 alunos</b> com estudo e sono, <b>sem nenhuma resposta</b>.",
            f"quais alunos <b>se parecem</b> e formam {'um grupo' if k == 1 else f'{k} grupos'} (o número de grupos é você quem escolhe: o <b>k</b> do K-means).",
            "<b>grupos numerados</b>. Eles não vêm com nome: quem interpreta o que cada grupo significa é você.")
    _experimente([
        "Passe de **2 para 4 grupos**: a divisão fica mais fina. Não existe número “certo”; o que importa é se os grupos ajudam a entender os alunos.",
        "Ligue **“Revelar quem passou”**: o computador não via isso, mas os grupos têm taxas de aprovação muito diferentes.",
        "Com **5 grupos** alguns ficam parecidos demais. Com 1 grupo, não há o que separar.",
    ])


def _exp_robo():
    ep = st.session_state[K + "ep"]
    snaps, avs = _robo()
    av = avs[ep]
    st.markdown(_pergunta("Como um robô descobre o caminho até o <b>tesouro</b>, se ninguém mostra o caminho?",
                          "Ele não tem exemplos com resposta. Só recebe pontos: +10 no tesouro, −10 no buraco e −1 a cada passo (para ter pressa)."),
                unsafe_allow_html=True)
    st.select_slider("Quantas tentativas de treino o robô já fez", TENTATIVAS, key=K + "ep")
    total, certas = len(LIVRES), len(av["certas"])
    fim = {"tesouro": f"seguindo as setas desde o início, <b>chega ao tesouro em {av['passos']} passos</b> ✔",
           "buraco": "seguindo as setas desde o início, <b>cai no buraco</b>",
           "círculos": "seguindo as setas desde o início, <b>fica andando em círculos</b>",
           "não chegou": "seguindo as setas desde o início, <b>ainda não chega</b> ao tesouro",
           "sem conhecimento": "ele ainda <b>não aprendeu nada</b>: não sabe para que lado ir"}[av["fim"]]
    if ep == 0:
        st.markdown(_resultado("🎯 O que o robô sabe", "Ainda nada", fim, alerta=True), unsafe_allow_html=True)
    else:
        barra = f'<div class="barra-prob"><i style="width:{certas / total * 100:.0f}%;background:{VERDE}"></i></div>'
        st.markdown(_resultado("🎯 O que o robô sabe", f"Acerta o movimento em {certas} de {total} casas",
                               f"depois de <b>{ep}</b> tentativas · {fim}", alerta=av["fim"] != "tesouro", barra=barra), unsafe_allow_html=True)
    c1, c2 = st.columns([1.35, 1])
    with c1:
        _mostrar(_fig_robo(snaps[ep], av, ep))
    with c2:
        setas = ("As **escuras** estão certas; as **rosas**, ainda erradas." if ep else "Ainda não há setas: o robô não sabe nada.")
        st.markdown("**Como ler o mapa**\n\n"
                    f"- **Setas:** o que o robô acha melhor fazer em cada casa. {setas}\n"
                    "- **Faixa laranja:** o caminho dele, seguindo as setas desde o início (**R**).\n"
                    "- **Cor da casa:** mais verde, mais promissora; mais rosa, mais perigosa.")
    _passos("só <b>pontos</b> (recompensas) depois de cada movimento. Ninguém diz qual é o caminho certo.",
            "por <b>tentativa e erro</b>: os movimentos que levam a mais pontos viram hábito (as setas).",
            "uma <b>estratégia</b>: em cada casa, para que lado ir.")
    _experimente([
        "Suba de **0 até 100 tentativas**: as setas escuras (certas) vão tomando o mapa, até o robô ir direto ao tesouro.",
        "Com **poucas tentativas** o robô até tem setas, mas elas ainda levam a lugar nenhum. Repare: mesmo com quase todas as setas certas, "
        "**basta uma errada no caminho** para ele andar em círculos.",
        "Repare que **ninguém ensinou o caminho**: ele descobriu sozinho, só pelos pontos.",
    ])


# ================================================================== resumo e desafio
def _resumo():
    with st.expander("📋 Resumo dos quatro tipos (para guardar)"):
        st.markdown("Em todos os tipos o computador **recebe** dados, **aprende** uma regra e **devolve** algo. "
                    "O que muda é a **coluna de resposta**: um número, uma categoria, nenhuma, ou só recompensas.")
        st.markdown(
            '<table class="tab-ml"><thead><tr><th>Tipo</th><th>Os exemplos têm resposta?</th><th>O computador devolve…</th><th>Exemplo</th></tr></thead><tbody>'
            "<tr><td>🔢 Regressão</td><td>Sim, e a resposta é um <b>número</b></td><td>um número</td><td>a nota na prova</td></tr>"
            "<tr><td>🏷️ Classificação</td><td>Sim, e a resposta é uma <b>categoria</b></td><td>uma categoria</td><td>passa ou reprova</td></tr>"
            "<tr><td>🧩 Agrupamento</td><td>Não</td><td>grupos numerados</td><td>perfis de alunos</td></tr>"
            "<tr><td>🎮 Reforço</td><td>Não, só recompensas</td><td>uma estratégia</td><td>o robô e o tesouro</td></tr>"
            "</tbody></table>", unsafe_allow_html=True)


CENARIOS = [
    dict(titulo="Preço de imóveis", tipo="num", historia="Uma imobiliária quer estimar quanto vale um imóvel antes de anunciá-lo.",
         cols=[("Área", "m²", "feat"), ("Quartos", "", "feat"), ("Bairro", "", "feat"), ("Preço de venda", "R$ mil", "alvo")],
         linhas=[["54", "2", "Centro", "380"], ["82", "3", "Jardins", "610"], ["120", "4", "Centro", "950"]],
         porque="A coluna em destaque (**Preço**) é um **número**."),
    dict(titulo="Caixa de e-mails", tipo="cat", historia="Um serviço de e-mail quer separar o spam das mensagens normais.",
         cols=[("Palavras em CAIXA ALTA", "", "feat"), ("Links", "", "feat"), ("Remetente conhecido?", "", "feat"), ("É spam?", "", "alvo")],
         linhas=[["12", "5", "não", "sim"], ["0", "1", "sim", "não"], ["3", "0", "sim", "não"]],
         porque="A coluna em destaque (**É spam?**) tem **categorias** (sim ou não)."),
    dict(titulo="Clientes de uma loja", tipo="grp", historia="Uma loja quer entender seus clientes, mas ninguém classificou os perfis antes.",
         cols=[("Idade", "anos", "feat"), ("Gasto mensal", "R$", "feat"), ("Visitas", "por mês", "feat"), ("Perfil", "", "nao")],
         linhas=[["23", "180", "6", ""], ["47", "950", "2", ""], ["35", "420", "4", ""]],
         porque="**Não existe coluna de resposta**: o computador só procura clientes parecidos."),
    dict(titulo="Robô que aprende a andar", tipo="rec", historia="Um robô aprende a andar sem cair. Ninguém mostra como: ele tenta e ganha ou perde pontos.",
         cols=[("Tentativa", "", "off"), ("O que o robô fez", "", "off"), ("Resultado", "", "off"), ("Pontos", "recebidos", "rec")],
         linhas=[["1", "passo curto", "não caiu", "+1"], ["2", "passo longo demais", "caiu", "−10"], ["3", "passo médio", "não caiu", "+1"]],
         porque="Não há resposta pronta: só **pontos** depois de cada ação (recompensas)."),
    dict(titulo="Temperatura de amanhã", tipo="num", historia="Um serviço de clima quer prever a temperatura de amanhã a partir do histórico.",
         cols=[("Mês", "", "feat"), ("Umidade", "%", "feat"), ("Pressão", "hPa", "feat"), ("Temperatura de amanhã", "°C", "alvo")],
         linhas=[["Jan", "78", "1011", "29"], ["Jul", "60", "1018", "21"], ["Out", "70", "1014", "26"]],
         porque="A coluna em destaque (**Temperatura**) é um **número**."),
    dict(titulo="Fraude no cartão", tipo="cat", historia="Um banco quer descobrir quais compras são fraude.",
         cols=[("Valor", "R$", "feat"), ("Horário", "", "feat"), ("País", "", "feat"), ("É fraude?", "", "alvo")],
         linhas=[["89", "14h", "Brasil", "não"], ["4.200", "3h", "Outro", "sim"], ["35", "19h", "Brasil", "não"]],
         porque="A coluna em destaque (**É fraude?**) tem **categorias** (sim ou não)."),
]


def _desafio():
    st.markdown("Agora é com você. Em cada cenário, **olhe a coluna de resposta** (a verde ou a laranja) e escolha o tipo de problema.")
    with st.container(border=True):
        st.markdown("**🔎 Como descobrir o tipo, em duas perguntas:**\n\n"
                    "1. Existe uma **coluna com a resposta certa** nos exemplos? **Não** → agrupamento (nenhuma resposta) ou reforço (só recompensas).\n"
                    "2. **Sim** → a resposta é um **número** (regressão) ou uma **categoria** (classificação)?")
    # a resposta atual já está no estado antes de o placar ser desenhado: assim o placar nunca atrasa um clique
    i = st.session_state.get(K + "cen")
    i = 0 if i is None else i
    c = CENARIOS[i]
    certos = st.session_state.setdefault(K + "certos", set())
    r = st.session_state.get(f"{K}resp{i}")
    if r is not None:
        (certos.add if r == c["tipo"] else certos.discard)(i)
    if len(certos) == len(CENARIOS):
        st.success("🎉 Você acertou os 6 cenários! O segredo é sempre o mesmo: **olhe a coluna de resposta**.")
    else:
        st.markdown(f"**Você acertou {len(certos)} de {len(CENARIOS)}.**")
    st.segmented_control("Cenário", list(range(len(CENARIOS))), format_func=lambda j: f"{j + 1}{' ✓' if j in certos else ''}",
                         key=K + "cen", on_change=_fixa, args=(K + "cen",), label_visibility="collapsed")
    st.markdown(f"#### {i + 1}. {c['titulo']}")
    st.markdown(_pergunta(c["historia"]), unsafe_allow_html=True)
    st.markdown(_tabela(c["cols"], c["linhas"]), unsafe_allow_html=True)
    nomes = {"num": "🔢 Regressão", "cat": "🏷️ Classificação", "grp": "🧩 Agrupamento", "rec": "🎮 Reforço"}
    st.radio("Que tipo de problema é este?", list(nomes), format_func=nomes.get, index=None, horizontal=True, key=f"{K}resp{i}")
    if r is None:
        return
    if r == c["tipo"]:
        st.success(f"✅ Isso mesmo! {c['porque']} → **{TIPOS[c['tipo']]['nome']}**.")
    else:
        st.error(f"Ainda não. {c['porque']} → o certo é **{TIPOS[c['tipo']]['nome']}**.")


# ================================================================== ponto de entrada
def lab():
    padrao = {"fam": "sim", "fam_ult": "sim", "sub": "num", "sub_ult": "num", "cen": 0, "cen_ult": 0, "h": 12, "n": 40, "ch": 16, "cs": 7.5, "pre": None,
              "k": 4, "rev": False, "ep": 20}
    for chave, valor in padrao.items():
        st.session_state.setdefault(K + chave, valor)
    aba_explorar, aba_desafio = st.tabs(["🔬 Explorar", "🕵️ Desafio"])
    with aba_explorar:
        _mapa()
        {"num": _exp_numero, "cat": _exp_categoria, "grp": _exp_grupos, "rec": _exp_robo}[_tipo_atual()]()
        _resumo()
    with aba_desafio:
        _desafio()
