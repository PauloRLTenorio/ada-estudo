"""Página de Privacidade (texto verdadeiro para os dois modos: com e sem login configurado)."""
import streamlit as st

from core import progresso


def render():
    st.title("Privacidade")
    st.markdown("Este é um material de estudo independente. Aqui está, sem rodeios, o que acontece com os seus dados.")
    st.subheader("Sem entrar")
    st.markdown(
        "- Nada é gravado: nem no servidor, nem no seu navegador.\n"
        "- O progresso das paradas vale só enquanto a aba está aberta.\n"
        "- Não há anúncios, nem ferramentas de análise ou rastreamento."
    )
    if progresso.disponivel():
        st.subheader("Entrando com o Google (opcional)")
        st.markdown(
            "- **O que é guardado:** apenas a lista de paradas que você concluiu, o número do último cartão que você viu em cada parada e a data da última atualização.\n"
            "- **O que não é guardado:** seu nome, e-mail e foto. O identificador no banco é um código embaralhado "
            "(HMAC) do seu usuário no Google, sem como voltar ao seu e-mail. Seu e-mail aparece na barra lateral só para você saber em qual conta está conectado; ele não é gravado.\n"
            "- **Onde:** banco Firestore (Google Firebase), acessado apenas pelo servidor do app. O acesso direto ao banco é negado por regra.\n"
            "- **Cookie:** o login usa um cookie de sessão para manter você conectado; ele é removido ao sair.\n"
            "- **Para que serve:** só para você continuar de onde parou em qualquer aparelho.\n"
            "- **Apagar:** na barra lateral, em *Privacidade e dados* → *Apagar meus dados*. Isso remove o registro do banco."
        )
    st.subheader("Dados dos exercícios")
    st.markdown("Os laboratórios usam conjuntos públicos (scikit-learn) ou dados sintéticos gerados na hora. Nada do que você digita ou ajusta nos laboratórios é enviado a lugar nenhum.")
