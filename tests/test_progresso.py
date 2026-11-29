"""Progresso na nuvem: login opcional + Firestore (banco de mentira). Rode: python -m pytest tests/test_progresso.py -q"""
import hashlib
import hmac
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ)); sys.path.insert(0, str(RAIZ / "tests"))

import _fake  # noqa: E402
from streamlit.testing.v1 import AppTest  # noqa: E402

HARNESS = str(RAIZ / "tests" / "_harness_progresso.py")
A, B = "google-sub-111", "google-sub-222"


def sessao(**cenario):
    at = AppTest.from_file(HARNESS, default_timeout=60)
    at.session_state["_cenario"] = cenario
    at.run()
    assert not at.exception, [str(e.value) for e in at.exception]
    return at


def uid(sub):
    return hmac.new(b"pimenta-de-teste", sub.encode(), hashlib.sha256).hexdigest()[:40]


def test_sem_login_nada_e_gravado():
    _fake.reset()
    at = sessao(logado=False, acao="marcar:t1-01-o-que-e-ml")
    assert at.session_state["_saida"] == ["t1-01-o-que-e-ml"]      # vale na sessão
    assert _fake.STORE == {} and _fake.CHAMADAS == {"get": 0, "set": 0, "delete": 0}  # mas nada vai ao banco


def test_sem_configuracao_o_app_segue_funcionando():
    _fake.reset()
    at = sessao(configurado=False, logado=True, acao="marcar:t1-01-o-que-e-ml")
    assert at.session_state["_saida"] == ["t1-01-o-que-e-ml"]
    assert _fake.CHAMADAS["set"] == 0


def test_login_grava_e_nova_sessao_recupera():
    _fake.reset()
    sessao(logado=True, sub=A, acao="marcar:t1-01-o-que-e-ml")
    assert _fake.STORE[uid(A)]["feitas"] == ["t1-01-o-que-e-ml"]
    # "fecha e reabre o app" (nova sessão) com a mesma pessoa
    at = sessao(logado=True, sub=A)
    assert at.session_state["_saida"] == ["t1-01-o-que-e-ml"]
    # e acumula
    sessao(logado=True, sub=A, acao="marcar:t2-16-projeto-comandos")
    assert sorted(_fake.STORE[uid(A)]["feitas"]) == ["t1-01-o-que-e-ml", "t2-16-projeto-comandos"]


def test_outra_pessoa_nao_ve_o_progresso():
    _fake.reset()
    sessao(logado=True, sub=A, acao="marcar:t1-01-o-que-e-ml")
    at = sessao(logado=True, sub=B)
    assert at.session_state["_saida"] == []
    assert uid(B) not in _fake.STORE


def test_so_grava_quando_ha_novidade():
    _fake.reset()
    sessao(logado=True, sub=A, acao="marcar:t1-01-o-que-e-ml")
    antes = _fake.CHAMADAS["set"]
    sessao(logado=True, sub=A, acao="marcar:t1-01-o-que-e-ml")      # já estava concluída
    assert _fake.CHAMADAS["set"] == antes


def test_falha_do_banco_nao_quebra_o_app():
    _fake.reset()
    at = sessao(logado=True, sub=A, falha=True, acao="marcar:t1-01-o-que-e-ml")
    assert at.session_state["_saida"] == ["t1-01-o-que-e-ml"]      # continua valendo na sessão
    assert at.session_state["_prog_erro"] is True


def test_ids_desconhecidos_sao_ignorados():
    _fake.reset()
    _fake.STORE[uid(A)] = {"feitas": ["t1-01-o-que-e-ml", "<script>alert(1)</script>", 42, "inexistente"]}
    at = sessao(logado=True, sub=A)
    assert at.session_state["_saida"] == ["t1-01-o-que-e-ml"]


def test_apagar_meus_dados():
    _fake.reset()
    sessao(logado=True, sub=A, acao="marcar:t1-01-o-que-e-ml")
    assert uid(A) in _fake.STORE
    at = sessao(logado=True, sub=A, acao="apagar")
    assert uid(A) not in _fake.STORE and at.session_state["_saida"] == []


def test_privacidade_so_a_lista_e_id_embaralhado():
    _fake.reset()
    sessao(logado=True, sub=A, acao="marcar:t1-01-o-que-e-ml")
    (chave, doc), = _fake.STORE.items()
    assert A not in chave and "@" not in chave and len(chave) == 40          # id embaralhado, sem o sub nem e-mail
    assert set(doc) <= {"feitas", "posicao", "atualizado"}                            # nada de nome, e-mail ou foto


def test_progresso_concluido_antes_de_entrar_tambem_e_guardado():
    _fake.reset()
    _fake.STORE[uid(A)] = {"feitas": ["t1-02-modelar-na-pratica"]}
    at = AppTest.from_file(HARNESS, default_timeout=60)
    at.session_state["_cenario"] = {"logado": True, "sub": A}
    at.session_state["_feitas"] = {"t1-01-o-que-e-ml"}                       # concluída antes do login
    at.run()
    assert not at.exception
    assert sorted(_fake.STORE[uid(A)]["feitas"]) == ["t1-01-o-que-e-ml", "t1-02-modelar-na-pratica"]


def test_dependencias_do_login_estao_instaladas():
    # st.login precisa do cliente Starlette do Authlib, que importa httpx; sem isso o login dá "Internal server error"
    from authlib.integrations import starlette_client  # noqa: F401


def test_barra_lateral_mostra_o_email_de_quem_esta_logado():
    def app(raiz):
        import sys
        sys.path.insert(0, raiz)
        from core import progresso
        progresso.disponivel = lambda: True
        progresso.logado = lambda: True
        progresso._email = lambda: "pessoa@exemplo.com"
        progresso.barra_lateral(set())

    at = AppTest.from_function(app, args=(str(RAIZ),), default_timeout=30).run()
    assert not at.exception
    legendas = " ".join(c.value for c in at.caption)
    assert "pessoa@exemplo.com" in legendas and "conectado" in legendas.lower()


def test_cartao_em_que_parou_volta_na_nova_sessao():
    _fake.reset()
    sessao(logado=True, sub=A, acao="cartao:t1-01-o-que-e-ml:4")
    assert _fake.STORE[uid(A)]["posicao"] == {"t1-01-o-que-e-ml": 4}
    at = sessao(logado=True, sub=A)                                          # "fecha e reabre o app"
    assert at.session_state["_saida_cartoes"] == {"t1-01-o-que-e-ml": 4}


def test_posicao_e_concluidas_nao_se_apagam_entre_si():
    _fake.reset()
    sessao(logado=True, sub=A, acao="marcar:t1-01-o-que-e-ml")
    sessao(logado=True, sub=A, acao="cartao:t1-02-modelar-na-pratica:3")
    sessao(logado=True, sub=A, acao="cartao:t1-01-o-que-e-ml:2")             # outra parada: soma, não substitui
    doc = _fake.STORE[uid(A)]
    assert doc["feitas"] == ["t1-01-o-que-e-ml"]
    assert doc["posicao"] == {"t1-02-modelar-na-pratica": 3, "t1-01-o-que-e-ml": 2}
    sessao(logado=True, sub=A, acao="marcar:t2-16-projeto-comandos")         # concluir não perde as posições
    assert _fake.STORE[uid(A)]["posicao"] == {"t1-02-modelar-na-pratica": 3, "t1-01-o-que-e-ml": 2}


def test_posicao_sem_login_nada_e_gravado():
    _fake.reset()
    at = sessao(logado=False, acao="cartao:t1-01-o-que-e-ml:4")
    assert at.session_state["_saida_cartoes"] == {"t1-01-o-que-e-ml": 4}     # vale na sessão
    assert _fake.STORE == {} and _fake.CHAMADAS["set"] == 0


def test_posicao_invalida_e_ignorada():
    _fake.reset()
    _fake.STORE[uid(A)] = {"posicao": {"t1-01-o-que-e-ml": "4", "inexistente": 2, "t1-02-modelar-na-pratica": -1,
                                       "t2-16-projeto-comandos": 3}}
    at = sessao(logado=True, sub=A)
    assert at.session_state["_saida_cartoes"] == {"t2-16-projeto-comandos": 3}


def test_apagar_tambem_zera_a_posicao():
    _fake.reset()
    sessao(logado=True, sub=A, acao="cartao:t1-01-o-que-e-ml:4")
    at = sessao(logado=True, sub=A, acao="apagar")
    assert uid(A) not in _fake.STORE and "t1-01-o-que-e-ml" not in at.session_state["_saida_cartoes"]
