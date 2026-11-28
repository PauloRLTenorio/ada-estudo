"""Script usado pelo AppTest: renderiza UMA parada (url e seção vêm do session_state)."""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core import lesson as L, theme  # noqa: E402
from core.registry import TRILHAS, carregar  # noqa: E402

theme.aplicar()
por_trilha = carregar()
alvo = st.session_state["_url"]
for les in (x for v in por_trilha.values() for x in v):
    if les.url == alvo:
        L.render(les, len(por_trilha[les.trilha]), TRILHAS[les.trilha]["curto"])
        break
else:
    raise RuntimeError(f"parada não encontrada: {alvo}")
