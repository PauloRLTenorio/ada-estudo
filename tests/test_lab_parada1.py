"""Laboratório da parada 1: os números que sustentam os textos e o comportamento do desafio.
Rode: python -m pytest tests/test_lab_parada1.py -q"""
import sys
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

from streamlit.testing.v1 import AppTest  # noqa: E402

from lessons import _t1_01_laboratorio as L  # noqa: E402


def test_dados_sao_fixos_e_a_divisao_nao_mistura_treino_e_teste():
    df = L.alunos()
    ordem, teste = L.ordem_treino()
    assert len(df) == 150 and .3 < df["passou"].mean() < .5
    assert not set(ordem) & set(teste) and len(ordem) + len(teste) == len(df)
    assert (L.alunos().values == df.values).all()                       # sempre os mesmos números


def test_regressao_aprende_a_regra_e_melhora_com_mais_exemplos():
    df, (ordem, teste) = L.alunos(), L.ordem_treino()
    erro = {}
    for n in (5, 110):
        m = L._reta(n)
        assert m.coef_[0] > 0                                          # estudar mais, nota maior
        erro[n] = np.abs(m.predict(df[["estudo"]].values[teste]) - df["nota"].values[teste]).mean()
    assert erro[110] < erro[5] and erro[110] < 1.0


def test_classificacao_acerta_bem_em_alunos_novos():
    df, (ordem, teste) = L.alunos(), L.ordem_treino()
    m = L._divisa(110)
    acerto = (m.predict(df[["estudo", "sono"]].values[teste]) == df["passou"].values[teste]).mean()
    assert acerto >= .85
    assert m.predict_proba([[16, 7.5]])[0, 1] > .9 and m.predict_proba([[3, 6.5]])[0, 1] < .1   # os exemplos prontos fazem sentido


def test_agrupamento_com_4_grupos_recupera_os_perfis_dos_alunos():
    rot = L._grupos(4)
    perfil = np.repeat(np.arange(4), [n for n, *_ in L.PERFIS])
    pureza = sum(np.bincount(perfil[rot == g]).max() for g in range(4)) / len(rot)
    assert pureza >= .9
    assert set(np.unique(L._grupos(1))) == {0} and len(np.unique(L._grupos(5))) == 5


def test_robo_aprende_com_a_pratica_e_chega_ao_tesouro():
    snaps, av = L._robo()
    assert av[0]["fim"] == "sem conhecimento" and len(av[0]["certas"]) == 0
    certas = [len(av[e]["certas"]) for e in L.TENTATIVAS]
    assert certas[-1] >= len(L.LIVRES) - 1                             # no fim, quase todas as setas certas
    assert certas[-2] >= certas[2]                                     # e a prática ajuda
    assert av[L.TENTATIVAS[-1]]["fim"] == "tesouro" and av[L.TENTATIVAS[-1]]["passos"] == 8


def _app(raiz):
    import sys
    sys.path.insert(0, raiz)
    from lessons._t1_01_laboratorio import lab
    lab()


def test_desafio_conta_o_acerto_na_hora_e_explica_o_erro():
    at = AppTest.from_function(_app, args=(str(RAIZ),), default_timeout=60)
    at.session_state["t101_cen"] = 1                                   # cenário 2: caixa de e-mails (classificação)
    at.session_state["t101_resp1"] = "cat"
    at.run()
    assert not at.exception
    assert any("Você acertou 1 de 6" in m.value for m in at.markdown)  # o placar não atrasa um clique
    assert any("Isso mesmo" in s.value for s in at.success)
    at.session_state["t101_resp1"] = "num"
    at.run()
    assert not at.exception
    assert any("o certo é" in e.value and "<b>" not in e.value for e in at.error)   # explicação sem marcas de HTML soltas


def test_os_quatro_tipos_abrem_sem_erro():
    for estado in ({"t101_fam": "sim", "t101_sub": "num"}, {"t101_fam": "sim", "t101_sub": "cat"},
                   {"t101_fam": "nao"}, {"t101_fam": "rec"}):
        at = AppTest.from_function(_app, args=(str(RAIZ),), default_timeout=60)
        for k, v in estado.items():
            at.session_state[k] = v
        at.run()
        assert not at.exception, (estado, [str(e.value) for e in at.exception])
