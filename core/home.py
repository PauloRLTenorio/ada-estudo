"""Página inicial: apresentação, como estudar e o mapa das trilhas."""
import streamlit as st

from core import progresso, theme
from core.lesson import feitas
from core.registry import TRILHAS


def render(por_trilha, paginas):
    st.markdown(
        '<div class="hero"><div class="tag">Revisão e estudo · Machine Learning, redes neurais e dados não estruturados</div>'
        "<h1>Do primeiro conceito ao modelo funcionando</h1>"
        "<p>Duas trilhas, em ordem progressiva, para estudar Machine Learning do zero até redes neurais, imagens e áudio: "
        "cartões curtos para entender, laboratórios para mexer e simular, quiz para fixar e código para levar. "
        "Comece pela Trilha 1 e vá avançando — cada parada se apoia na anterior.</p></div>",
        unsafe_allow_html=True,
    )

    total = sum(len(v) for v in por_trilha.values())
    ok = len(feitas())
    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(theme.kpi(len(por_trilha["t1"]) + len(por_trilha["t2"]), "paradas no total"), unsafe_allow_html=True)
    c2.markdown(theme.kpi(len(por_trilha["t1"]), "na Trilha 1"), unsafe_allow_html=True)
    c3.markdown(theme.kpi(len(por_trilha["t2"]), "na Trilha 2"), unsafe_allow_html=True)
    c4.markdown(theme.kpi(f"{ok}/{total}", "concluídas nesta sessão"), unsafe_allow_html=True)

    if progresso.disponivel() and not progresso.logado():
        st.info("💾 Quer guardar o seu progresso? Use **Entrar com o Google** na barra lateral. Sem entrar, tudo funciona — só não fica salvo.")
    st.write("")
    a, b, c = st.columns(3)
    with a:
        st.markdown("#### 🃏 1. Cartões")
        st.write("Ideias em pedaços pequenos, na ordem certa. Uma de cada vez.")
    with b:
        st.markdown("#### 🧪 2. Laboratório")
        st.write("Mexa nos botões e veja o modelo mudar. É aqui que a intuição nasce.")
    with c:
        st.markdown("#### ✅ 3. Quiz + código")
        st.write("Confira o que entendeu e leve o código mínimo para o seu notebook.")

    for chave, info in TRILHAS.items():
        st.markdown("---")
        st.subheader(info["nome"])
        st.caption(info["curso"])
        st.write(info["resumo"])
        lista = por_trilha.get(chave, [])
        if not lista:
            st.info("Em construção.")
            continue
        parte_atual = None
        for les in lista:
            if les.parte != parte_atual:
                parte_atual = les.parte
                st.markdown(f"**{parte_atual}**")
            marca = "✅" if les.url in feitas() else "▫️"
            st.page_link(paginas[les.url], label=f"{les.num}. {les.titulo}", icon=marca, help=les.ideia)

    st.markdown("---")
    if progresso.disponivel():
        st.caption(
            "Material de estudo independente, escrito em palavras próprias. Sem anúncios e sem rastreamento. "
            "Entrar com o Google é **opcional**: sem entrar, nada é salvo e o progresso vale só nesta sessão; "
            "entrando, guardo apenas **quais paradas você concluiu** (sem nome, e-mail nem foto) e você pode apagar tudo a qualquer momento. "
            "Detalhes na página **Privacidade**."
        )
    else:
        st.caption(
            "Material de estudo independente, escrito em palavras próprias. "
            "Sem rastreamento, sem cookies, sem envio de dados: seu progresso fica só nesta sessão do navegador."
        )
