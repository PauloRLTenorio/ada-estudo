"""Modelo de uma 'parada' (aula) e o visualizador: cartões, laboratório, quiz, código e fontes."""
from __future__ import annotations

import html
from dataclasses import dataclass, field
from typing import Callable

import streamlit as st

from core import progresso, theme

TIPOS = {"ideia": "ideia-c", "cuidado": "cuidado-c", "dica": "dica-c", "formula": "formula-c"}
ROTULO_TIPO = {"ideia": "Ideia", "cuidado": "Cuidado", "dica": "Dica prática", "formula": "Fórmula"}


@dataclass
class Card:
    titulo: str
    texto: str  # Markdown simples (renderizado pelo Streamlit)
    tipo: str = "ideia"
    destaque: str | None = None  # frase curta para levar


@dataclass
class Q:
    pergunta: str
    opcoes: list[str]
    correta: int
    explicacao: str


@dataclass
class Lesson:
    id: str
    trilha: str  # "t1" | "t2"
    num: int
    titulo: str
    ideia: str
    duracao: str
    cards: list[Card]
    lab: Callable[[], None]
    quiz: list[Q]
    codigo: str
    lab_titulo: str = "Laboratório"
    lab_objetivo: str = ""  # Markdown: o que a pessoa vai descobrir + o que cada controle faz (aparece ANTES do laboratório)
    lab_observe: str = ""   # Markdown: o que olhar no resultado e o que concluir (aparece DEPOIS do laboratório)
    lab_guiado: bool = False  # True: o laboratório se explica sozinho (pergunta, passos, "experimente") e dispensa as duas caixas acima
    parte: str = ""  # agrupamento progressivo no mapa (ex.: "Parte 1 · Primeiros passos")
    estados_teste: list = field(default_factory=list)  # variações de session_state a exercitar nos testes (passos do laboratório)

    @property
    def url(self):
        return f"{self.trilha}-{self.num:02d}-{self.id}"


# ---------------------------------------------------------------- estado / progresso
def feitas() -> set:
    return st.session_state.setdefault("_feitas", set())


def marcar(lesson: Lesson):
    if lesson.url in feitas():
        return
    feitas().add(lesson.url)
    progresso.salvar(feitas())  # só grava se a pessoa entrou com o Google; senão não faz nada


# ---------------------------------------------------------------- cartões
def _cartoes(lesson: Lesson):
    k = f"cartao:{lesson.url}"
    n = len(lesson.cards)
    i = st.session_state.setdefault(k, 0)
    i = max(0, min(i, n - 1))
    c = lesson.cards[i]
    tipo = c.tipo if c.tipo in TIPOS else "ideia"
    with st.container(border=True, key=f"cartao_{tipo}"):
        st.markdown(f'<div class="num">{ROTULO_TIPO[tipo]} · {i + 1} de {n}</div>', unsafe_allow_html=True)
        st.markdown(f"### {c.titulo}")
        st.markdown(c.texto)
        if c.destaque:
            st.markdown(f'<div class="destaque">💡 <b>Para levar:</b> {c.destaque}</div>', unsafe_allow_html=True)
    pontos = "".join(
        f'<span class="{"on" if j == i else ("feito" if j < i else "")}"></span>' for j in range(n)
    )
    st.markdown(f'<div class="pontos">{pontos}</div>', unsafe_allow_html=True)
    a, b, c3 = st.columns([1, 2, 1])
    if a.button("← Anterior", key=f"{k}:ant", disabled=i == 0, width="stretch"):
        st.session_state[k] = i - 1
        progresso.guardar_posicao(lesson.url, i - 1)
        st.rerun()
    if i < n - 1:
        if c3.button("Próximo →", key=f"{k}:prox", type="primary", width="stretch"):
            st.session_state[k] = i + 1
            progresso.guardar_posicao(lesson.url, i + 1)
            st.rerun()
    else:
        c3.button("Fim dos cartões ✓", key=f"{k}:fim", disabled=True, width="stretch")
        b.info("Agora brinque no **Laboratório** e responda o **Quiz** para fechar a parada.")


# ---------------------------------------------------------------- quiz
def _quiz(lesson: Lesson):
    st.markdown("Responda, confira e leia a explicação. Pode refazer à vontade.")
    acertos = 0
    for qi, q in enumerate(lesson.quiz):
        key = f"quiz:{lesson.url}:{qi}"
        st.markdown(f"**{qi + 1}. {q.pergunta}**")
        escolha = st.radio("Sua resposta", q.opcoes, index=None, key=key, label_visibility="collapsed")
        if escolha is not None:
            if q.opcoes.index(escolha) == q.correta:
                acertos += 1
                st.success("Correto. " + q.explicacao)
            else:
                st.error("Ainda não. " + q.explicacao)
        st.write("")
    total = len(lesson.quiz)
    if total:
        st.progress(acertos / total, text=f"{acertos} de {total} corretas")
        if acertos == total:
            marcar(lesson)
            st.balloons() if not st.session_state.get(f"bal:{lesson.url}") else None
            st.session_state[f"bal:{lesson.url}"] = True
            st.success("Parada concluída! Ela aparece marcada no mapa do início.")


# ---------------------------------------------------------------- página
def render(lesson: Lesson, total_na_trilha: int, nome_trilha: str):
    st.markdown(
        f'<div class="parada-topo">{theme.chip(nome_trilha)}{theme.chip(f"Parada {lesson.num} de {total_na_trilha}", "ambar")}'
        f'{theme.chip(lesson.duracao, "cinza")}</div>',
        unsafe_allow_html=True,
    )
    st.title(lesson.titulo)
    st.markdown(f'<div class="ideia">{lesson.ideia}</div>', unsafe_allow_html=True)
    if lesson.url in feitas():
        st.caption("✅ Parada concluída")

    secoes = ["Cartões", lesson.lab_titulo, "Quiz", "Código"]
    escolha = st.segmented_control("Seção", secoes, default="Cartões", key=f"sec:{lesson.url}", label_visibility="collapsed")
    escolha = escolha or "Cartões"
    st.write("")
    if escolha == "Cartões":
        _cartoes(lesson)
    elif escolha == lesson.lab_titulo:
        if lesson.lab_objetivo and not lesson.lab_guiado:
            st.info("🎯 **O que você vai descobrir e como usar**\n\n" + lesson.lab_objetivo)
        lesson.lab()
        if lesson.lab_observe and not lesson.lab_guiado:
            with st.container(border=True):
                st.markdown("👀 **O que observar**\n\n" + lesson.lab_observe)
    elif escolha == "Quiz":
        _quiz(lesson)
    else:
        st.markdown("Código mínimo para reproduzir a ideia da parada (escrito para estudo; copie e rode no seu notebook):")
        st.code(lesson.codigo.strip("\n"), language="python")
