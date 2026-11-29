"""Script do AppTest: simula uma sessão (logada ou não) e executa uma ação sobre o progresso."""
import hashlib
import hmac
import sys
from pathlib import Path

import streamlit as st

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ)); sys.path.insert(0, str(RAIZ / "tests"))
import _fake  # noqa: E402
from core import lesson as L, progresso  # noqa: E402

c = st.session_state["_cenario"]
logado = c.get("logado", False)
progresso.disponivel = lambda: c.get("configurado", True)
progresso.logado = lambda: logado and c.get("configurado", True)
progresso._id_usuario = lambda: hmac.new(b"pimenta-de-teste", c.get("sub", "x").encode(), hashlib.sha256).hexdigest()[:40]
progresso._doc = lambda: _fake.FakeDoc(progresso._id_usuario(), falha=c.get("falha", False))

CONHECIDAS = {"t1-01-o-que-e-ml", "t1-02-modelar-na-pratica", "t2-16-projeto-comandos"}
progresso.carregar_se_preciso(L.feitas(), CONHECIDAS)

acao = c.get("acao")
if acao and acao.startswith("marcar:"):
    class _L:  # só precisa do atributo url
        url = acao.split(":", 1)[1]
    L.marcar(_L)
elif acao and acao.startswith("cartao:"):
    _, url, i = acao.split(":")
    st.session_state[f"cartao:{url}"] = int(i)
    progresso.guardar_posicao(url, int(i))
elif acao == "apagar":
    progresso.apagar_meus_dados(L.feitas())

st.session_state["_saida"] = sorted(L.feitas())
st.session_state["_saida_cartoes"] = {u: st.session_state[f"cartao:{u}"] for u in CONHECIDAS if f"cartao:{u}" in st.session_state}
