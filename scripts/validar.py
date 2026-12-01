#!/usr/bin/env python3
"""Valida o conteúdo do app e gera docs/FONTES.md.

    .venv/bin/python scripts/validar.py

Confere (falha com código 1 se algo estiver errado):
  1. estrutura de cada parada (ids únicos, numeração sem buracos, nº de cartões, quiz coerente, código, fontes);
  2. as fontes de cada parada (mapa PRIVADO em `_trabalho/fontes.json`, que nunca vai para o GitHub) existem no
     material de origem, também em `_trabalho/`; gera `_trabalho/FONTES.md` (privado);
  3. o repositório público não contém dados pessoais, material de terceiros (notebooks, CSVs, zips…) nem
     referências à instituição de origem do material.
Sem `_trabalho/`, as etapas 1 e 3 rodam normalmente e a 2 é pulada (aviso)."""
from __future__ import annotations

import re
import subprocess
import sys
import unicodedata
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

from core.registry import TRILHAS, carregar  # noqa: E402

erros: list[str] = []
avisos: list[str] = []


def norm(s: str) -> str:
    return unicodedata.normalize("NFC", s).casefold()


# ---------------------------------------------------------------- 1) estrutura
por_trilha = carregar()
todas = [l for v in por_trilha.values() for l in v]
urls = [l.url for l in todas]
if len(urls) != len(set(urls)):
    erros.append("urls de parada duplicadas")
for chave, lista in por_trilha.items():
    nums = [l.num for l in lista]
    if nums != list(range(1, len(nums) + 1)):
        erros.append(f"{chave}: numeração das paradas com buraco ou repetição: {nums}")
    partes_vistas = []
    for l in lista:
        if not partes_vistas or partes_vistas[-1] != l.parte:
            partes_vistas.append(l.parte)
    if len(partes_vistas) != len(set(partes_vistas)):
        erros.append(f"{chave}: partes não são contíguas: {partes_vistas}")
for l in todas:
    pre = f"[{l.url}]"
    if len(l.cards) < 4:
        erros.append(f"{pre} poucos cartões ({len(l.cards)})")
    for c in l.cards:
        if c.tipo not in ("ideia", "cuidado", "dica", "formula"):
            erros.append(f"{pre} tipo de cartão inválido: {c.tipo}")
        if len(c.texto.strip()) < 40:
            erros.append(f"{pre} cartão curto demais: {c.titulo}")
    if len(l.quiz) < 3:
        erros.append(f"{pre} quiz com menos de 3 perguntas")
    for q in l.quiz:
        if not (0 <= q.correta < len(q.opcoes)) or len(q.opcoes) < 3:
            erros.append(f"{pre} quiz inválido: {q.pergunta[:50]}")
        if len(set(q.opcoes)) != len(q.opcoes):
            erros.append(f"{pre} quiz com opções repetidas: {q.pergunta[:50]}")
    if not l.lab_guiado and (len(l.lab_objetivo.strip()) < 60 or len(l.lab_observe.strip()) < 40):
        erros.append(f"{pre} laboratório sem 'o que você vai descobrir' (lab_objetivo) ou sem 'o que observar' (lab_observe)")
    if len(l.codigo.strip()) < 80:
        erros.append(f"{pre} sem código de exemplo")
    try:
        compile(l.codigo, f"{l.url}.py", "exec")
    except SyntaxError as e:
        erros.append(f"{pre} código de exemplo com erro de sintaxe: {e}")

# ---------------------------------------------------------------- 2) fontes existem? (mapa privado)
trab = RAIZ / "_trabalho"
mapa_privado = trab / "fontes.json"
fontes_por_parada: dict[str, list[str]] = {}
if mapa_privado.exists():
    import json
    fontes_por_parada = json.loads(mapa_privado.read_text(encoding="utf-8"))
    indice: dict[str, dict[str, list[str]]] = {}
    for turma in ("1460", "1698"):
        base = trab / f"turma{turma}"
        topicos = [p.name for p in (base / "conteudo-didatico").glob("*/*.md")] if base.exists() else []
        arquivos = [str(p.relative_to(base / "arquivos")) for p in (base / "arquivos").rglob("*") if p.is_file()] if base.exists() else []
        indice[turma] = {"t": topicos, "a": arquivos}
    for l in todas:
        fs = fontes_por_parada.get(l.url, [])
        if not fs:
            erros.append(f"[{l.url}] sem fontes no mapa privado")
        for f in fs:
            if not re.match(r"^[ta]:(1460|1698):.+", f):
                erros.append(f"[{l.url}] fonte em formato inválido: {f!r}"); continue
            tipo, turma, ref = f.split(":", 2)
            if not any(norm(ref) in norm(x) for x in indice[turma][tipo]):
                erros.append(f"[{l.url}] fonte NÃO encontrada: {f}")
else:
    avisos.append("mapa privado _trabalho/fontes.json ausente: fontes não conferidas")

# ---------------------------------------------------------------- 3) privacidade e direitos
proibidos_ext = {".ipynb", ".csv", ".zip", ".pptx", ".pdf", ".html"}
try:
    rastreados = subprocess.run(["git", "ls-files"], cwd=RAIZ, capture_output=True, text=True, check=True).stdout.split("\n")
except Exception:  # sem git (ainda): varre o disco, ignorando o que o .gitignore exclui
    rastreados = [str(p.relative_to(RAIZ)) for p in RAIZ.rglob("*") if p.is_file()
                  and not any(x in p.parts for x in (".venv", "_trabalho", "__pycache__", ".git", ".pytest_cache"))]
termos = ["Paulo Roberto", "1460022", "lms.ada.tech", "lms-back", "gmail.com", "ada-lms-prd",
          "caixaverso", "Especialista em IA", "BEGIN PRIVATE KEY", "client_secret = \"GOCSPX", "turma 1460", "turma 1698", "turma1460", "turma1698", "_extraido"]
RE_ADA = re.compile(r"\bada\b", re.I)   # a palavra Ada (o algoritmo AdaBoost não casa)
for f in filter(None, rastreados):
    p = RAIZ / f
    if not p.is_file():
        continue
    if p.suffix.lower() in proibidos_ext and not f.startswith("docs/img"):
        erros.append(f"arquivo proibido no repositório (material de terceiros?): {f}")
    if p.suffix.lower() in (".py", ".md", ".toml", ".txt", ".json", ".yml", ".yaml"):
        txt = p.read_text(encoding="utf-8", errors="ignore")
        if f == "scripts/validar.py":
            continue
        for t in termos:
            if t.lower() in txt.lower():
                erros.append(f"termo sensível {t!r} encontrado em {f}")
        if RE_ADA.search(txt):
            erros.append(f"referência à instituição de origem (“Ada”) encontrada em {f}")

# ---------------------------------------------------------------- _trabalho/FONTES.md (privado)
if fontes_por_parada:
    linhas = ["# Fontes de cada parada (PRIVADO — não vai para o GitHub)", ""]
    for chave, info in TRILHAS.items():
        linhas += [f"## {info['nome']}", ""]
        for l in por_trilha[chave]:
            linhas.append(f"**{l.num}. {l.titulo}** (`{l.url}`)")
            for f in fontes_por_parada.get(l.url, []):
                tipo, turma, ref = f.split(":", 2)
                linhas.append(f"- {'Texto da plataforma' if tipo == 't' else 'Arquivo do drive'} · turma {turma} · `{ref}`")
            linhas.append("")
    (trab / "FONTES.md").write_text("\n".join(linhas) + "\n", encoding="utf-8")

# ---------------------------------------------------------------- resultado
print(f"{len(todas)} paradas · {sum(len(l.cards) for l in todas)} cartões · {sum(len(l.quiz) for l in todas)} perguntas")
for a in avisos:
    print("AVISO:", a)
if erros:
    print(f"\n{len(erros)} ERRO(S):")
    for e in erros:
        print(" -", e)
    sys.exit(1)
print("OK: estrutura, fontes (privadas) e privacidade conferidos.")
