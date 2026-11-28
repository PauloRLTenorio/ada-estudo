"""Roda cada parada, em cada seção, sem navegador; falha se algo levantar exceção.

Uso:  .venv/bin/python tests/test_paginas.py [filtro]      (ou)   .venv/bin/python -m pytest tests -q
"""
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

from streamlit.testing.v1 import AppTest  # noqa: E402

from core.registry import carregar  # noqa: E402


def testar(filtro=""):
    erros = []
    todas = [l for v in carregar().values() for l in v if filtro in l.url]
    for les in todas:
        for sec in ["Cartões", les.lab_titulo, "Quiz", "Código"]:
            t0 = time.time()
            at = AppTest.from_file(str(RAIZ / "tests" / "_harness.py"), default_timeout=240)
            at.session_state["_url"] = les.url
            at.session_state[f"sec:{les.url}"] = sec
            try:
                at.run()
            except Exception as e:  # noqa: BLE001
                erros.append((les.url, sec, repr(e)))
                continue
            msgs = [str(e.value) for e in at.exception]
            # sanidade: a seção realmente renderizou o que deveria
            if not msgs:
                if sec == "Cartões" and len(at.markdown) < 4:
                    msgs.append("cartões não renderizaram")
                if sec == les.lab_titulo and (len(at.slider) + len(at.selectbox) + len(at.checkbox) + len(at.radio)
                                              + len(at.button) + len(at.tabs) + len(at.select_slider) + len(at.number_input) + len(at.file_uploader)) == 0:
                    msgs.append("laboratório sem nenhum controle")
                if sec == "Quiz" and len(at.radio) != len(les.quiz):
                    msgs.append(f"quiz: {len(at.radio)} perguntas renderizadas, esperado {len(les.quiz)}")
                if sec == "Código" and len(at.code) < 1:
                    msgs.append("código não renderizou")
            if msgs:
                erros.append((les.url, sec, " | ".join(msgs)[:400]))
            print(f"{'OK ' if not msgs else 'ERR'} {les.url:44s} {sec:24s} {time.time() - t0:5.1f}s", flush=True)
    # variações extras do laboratório (passos/abas controlados por session_state)
    for les in todas:
        for est in les.estados_teste:
            at = AppTest.from_file(str(RAIZ / "tests" / "_harness.py"), default_timeout=240)
            at.session_state["_url"] = les.url
            at.session_state[f"sec:{les.url}"] = les.lab_titulo
            for k, v in est.items():
                at.session_state[k] = v
            at.run()
            msgs = [str(e.value) for e in at.exception]
            if msgs:
                erros.append((les.url, f"estado {est}", " | ".join(msgs)[:400]))
            print(f"{'OK ' if not msgs else 'ERR'} {les.url:44s} estado {str(est)[:40]}", flush=True)
    # responder o quiz corretamente deve concluir a parada
    for les in todas:
        at = AppTest.from_file(str(RAIZ / "tests" / "_harness.py"), default_timeout=240)
        at.session_state["_url"] = les.url
        at.session_state[f"sec:{les.url}"] = "Quiz"
        at.run()
        for q, radio in zip(les.quiz, at.radio):
            radio.set_value(q.opcoes[q.correta])
        at.run()
        msgs = [str(e.value) for e in at.exception]
        if not msgs and les.url not in at.session_state["_feitas"]:
            msgs.append("responder tudo certo não concluiu a parada")
        if msgs:
            erros.append((les.url, "quiz correto", " | ".join(msgs)[:300]))
    print("quiz verificado em", len(todas), "paradas", flush=True)
    return erros


def test_home():
    at = AppTest.from_file(str(RAIZ / "app.py"), default_timeout=120).run()
    assert not at.exception, [str(e.value) for e in at.exception]


def test_todas_as_paradas():
    assert not testar()


if __name__ == "__main__":
    filtro = sys.argv[1] if len(sys.argv) > 1 else ""
    e = testar(filtro)
    print("\nERROS:", len(e))
    for x in e:
        print(" -", x)
    sys.exit(1 if e else 0)
