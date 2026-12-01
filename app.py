"""Estudo de Machine Learning — ponto de entrada. Rode com:  streamlit run app.py"""
import streamlit as st

st.set_page_config(page_title="Estudo de Machine Learning", page_icon="🧭", layout="wide", initial_sidebar_state="expanded")

from core import home, lesson as L, privacidade, progresso, theme  # noqa: E402
from core.registry import TRILHAS, carregar  # noqa: E402

theme.aplicar()


def _ambiente_de_desenvolvimento() -> bool:
    """True só no app de desenvolvimento (endereço com 'desenvolvimento' ou porta local 8602). Não depende de segredos."""
    try:
        host = str(st.context.headers.get("host") or "").lower()
    except Exception:  # sem contexto (testes)
        return False
    return "desenvolvimento" in host or host.endswith(":8602")


if _ambiente_de_desenvolvimento():
    st.markdown('<div class="banner-dev">🧪 Versão de desenvolvimento</div>', unsafe_allow_html=True)

por_trilha = carregar()

paginas: dict[str, st.Page] = {}


def _fazer(les):
    def _pagina():
        L.render(les, len(por_trilha[les.trilha]), TRILHAS[les.trilha]["curto"])
    return _pagina


def _inicio():
    home.render(por_trilha, paginas)


pg_inicio = st.Page(_inicio, title="Início", icon="🧭", default=True)
menu = {"": [pg_inicio]}
for chave, lista in por_trilha.items():
    itens = []
    for les in lista:
        p = st.Page(_fazer(les), title=f"{les.num}. {les.titulo}", url_path=les.url)
        paginas[les.url] = p
        itens.append(p)
    if itens:
        menu[TRILHAS[chave]["nome"]] = itens

pg_privacidade = st.Page(privacidade.render, title="Privacidade", icon="🔒", url_path="privacidade")
menu["Sobre"] = [pg_privacidade]

total = sum(len(v) for v in por_trilha.values())
progresso.carregar_se_preciso(L.feitas(), {les.url for v in por_trilha.values() for les in v})
with st.sidebar:
    ok = len(L.feitas())
    st.markdown("**Seu progresso**" + ("" if progresso.logado() else " nesta sessão"))
    st.progress(ok / total if total else 0, text=f"{ok} de {total} paradas")
    progresso.barra_lateral(L.feitas())

pg = st.navigation(menu)
pg.run()
