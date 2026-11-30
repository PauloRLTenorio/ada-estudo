"""Progresso salvo na nuvem (opcional): login com Google + Firestore.

Regras do desenho:
  * Só salva quem ENTRA com o Google. Sem login, nada é gravado em lugar nenhum (nem no navegador).
  * Guarda apenas a lista de paradas concluídas e o número do último cartão visto em cada parada, ligados a um
    identificador embaralhado (HMAC) do usuário. Não guarda nome, e-mail nem foto.
  * O banco é acessado só pelo servidor do app (conta de serviço); as regras do Firestore negam todo acesso direto.
  * Se faltar configuração (segredos) ou o banco falhar, o app continua funcionando só com a sessão.

Configuração (segredos do Streamlit) em docs/PROGRESSO.md e .streamlit/secrets.toml.example.
"""
from __future__ import annotations

import hashlib
import hmac

import streamlit as st

# Esta branch (versão anterior) grava em uma coleção PRÓPRIA, para nunca misturar com o app principal (coleção "progresso").
COLECAO = "progresso_anterior"


# ---------------------------------------------------------------- configuração
def _segredos(chave: str):
    try:
        return st.secrets.get(chave)
    except Exception:  # sem arquivo de segredos
        return None


def disponivel() -> bool:
    """True se o login e o banco estão configurados neste ambiente."""
    return bool(_segredos("auth")) and bool(_segredos("firebase")) and hasattr(st, "login")


def logado() -> bool:
    try:
        return disponivel() and bool(st.user.is_logged_in)
    except Exception:
        return False


def _email() -> str | None:
    """E-mail da conta, só para mostrar na tela a quem está logado. Nunca é gravado."""
    try:
        e = str(st.user.get("email") or "").strip()
    except Exception:
        return None
    return e or None


def _id_usuario() -> str | None:
    """Identificador embaralhado (HMAC-SHA256 do 'sub' do Google com um segredo do app)."""
    try:
        sub = str(st.user.get("sub") or "")
        pimenta = str(_segredos("auth")["cookie_secret"])
    except Exception:
        return None
    if not sub:
        return None
    return hmac.new(pimenta.encode(), sub.encode(), hashlib.sha256).hexdigest()[:40]


@st.cache_resource(show_spinner=False)
def _cliente():
    from google.cloud import firestore
    from google.oauth2 import service_account

    info = dict(st.secrets["firebase"])
    cred = service_account.Credentials.from_service_account_info(info)
    return firestore.Client(project=info["project_id"], credentials=cred)


def _doc():
    uid = _id_usuario()
    return None if uid is None else _cliente().collection(COLECAO).document(uid)


# ---------------------------------------------------------------- leitura e escrita
def _validas(valores, conhecidas: set[str]) -> set[str]:
    return {v for v in (valores or []) if isinstance(v, str) and v in conhecidas}


def _posicoes_validas(valores, conhecidas: set[str]) -> dict[str, int]:
    if not isinstance(valores, dict):
        return {}
    return {u: v for u, v in valores.items()
            if u in conhecidas and isinstance(v, int) and not isinstance(v, bool) and 0 <= v <= 100}


def carregar_se_preciso(feitas: set, conhecidas: set[str]):
    """Uma vez por sessão: junta o que está salvo na nuvem com o que já foi feito nesta sessão."""
    if not logado() or st.session_state.get("_prog_carregado"):
        return
    try:
        snap = _doc().get()
        dados = (snap.to_dict() or {}) if snap.exists else {}
        salvas = _validas(dados.get("feitas"), conhecidas)
        for url, i in _posicoes_validas(dados.get("posicao"), conhecidas).items():
            st.session_state.setdefault(f"cartao:{url}", i)  # volta ao cartão em que parou
        novas = feitas - salvas
        feitas |= salvas
        st.session_state["_prog_carregado"] = True
        st.session_state["_prog_erro"] = False
        if novas:  # o que foi concluído antes de entrar também é guardado
            salvar(feitas)
    except Exception:
        st.session_state["_prog_erro"] = True
        st.session_state["_prog_carregado"] = True  # não insiste a cada interação


def salvar(feitas: set):
    if not logado():
        return
    try:
        from google.cloud import firestore

        # merge=True: grava só estes campos e preserva o resto do documento (ex.: as posições dos cartões)
        _doc().set({"feitas": sorted(feitas), "atualizado": firestore.SERVER_TIMESTAMP}, merge=True)
        st.session_state["_prog_erro"] = False
    except Exception:
        st.session_state["_prog_erro"] = True


def guardar_posicao(url: str, cartao: int):
    """Guarda em qual cartão (0, 1, 2...) a pessoa está nesta parada. Só grava se ela entrou com o Google."""
    if not logado():
        return
    try:
        from google.cloud import firestore

        # merge=True muda só esta parada; nunca apaga a lista de concluídas nem as outras posições
        _doc().set({"posicao": {url: int(cartao)}, "atualizado": firestore.SERVER_TIMESTAMP}, merge=True)
        st.session_state["_prog_erro"] = False
    except Exception:
        st.session_state["_prog_erro"] = True


def apagar_meus_dados(feitas: set):
    """Apaga o documento da pessoa no banco e zera o progresso da sessão."""
    try:
        d = _doc()
        if d is not None:
            d.delete()
        feitas.clear()
        for k in [k for k in st.session_state if str(k).startswith("cartao:")]:
            del st.session_state[k]  # volta ao primeiro cartão de cada parada
        st.session_state["_prog_erro"] = False
        return True
    except Exception:
        st.session_state["_prog_erro"] = True
        return False


# ---------------------------------------------------------------- interface (barra lateral)
def barra_lateral(feitas: set):
    if not disponivel():
        return
    st.markdown("---")
    if not logado():
        st.markdown("**💾 Salvar meu progresso**")
        st.caption("Entre com o Google para guardar quais paradas você concluiu e continuar de onde parou em qualquer aparelho. É opcional.")
        if st.button("Entrar com o Google", key="prog_entrar", width="stretch"):
            st.login()
        return
    st.markdown("**💾 Progresso salvo na sua conta**")
    email = _email()
    st.caption(f"✅ Você está conectado como `{email}`" if email else "✅ Você está conectado com o Google")
    if st.session_state.get("_prog_erro"):
        st.warning("Não consegui falar com o banco agora. Seu progresso vale nesta sessão e eu tento de novo na próxima conclusão.")
    else:
        st.caption("Cada parada concluída e o cartão em que você parou são gravados automaticamente.")
    if st.button("Sair", key="prog_sair", width="stretch"):
        st.logout()
    with st.expander("Privacidade e dados"):
        st.markdown(
            "Guardo **apenas a lista de paradas concluídas e o número do último cartão que você viu em cada parada**, ligados a um identificador embaralhado — **sem nome, e-mail nem foto**. "
            "O e-mail que aparece acima serve só para você saber em qual conta está; ele não é guardado. "
            "O login usa um cookie de sessão do Google/Streamlit só para manter você conectado."
        )
        ok = st.checkbox("Quero apagar meus dados salvos", key="prog_apagar_ok")
        if st.session_state.pop("_prog_msg", None) == "apagado":
            st.success("Dados apagados. Você pode sair com segurança.")
        if st.button("Apagar meus dados", key="prog_apagar", disabled=not ok, width="stretch"):
            if apagar_meus_dados(feitas):
                st.session_state["_prog_msg"] = "apagado"
                st.session_state["_prog_carregado"] = True  # não recarrega o que acabou de ser apagado
                st.rerun()
            else:
                st.error("Não foi possível apagar agora. Tente novamente em instantes.")
