#!/usr/bin/env python3
"""Monta os SEGREDOS do app (login com Google + Firestore) sem imprimir nenhuma chave na tela.

Uso (no seu terminal, dentro da pasta do projeto):

    .venv/bin/python scripts/gerar_segredos.py ~/Downloads/estudo-machine-learning-firebase-adminsdk-XXXX.json

O que faz:
  1. lê a chave de serviço do Firebase (o .json que você baixou);
  2. pede o ID do cliente e o segredo do cliente do login Google (o segredo é digitado sem aparecer);
  3. gera um segredo de cookie aleatório;
  4. grava `.streamlit/secrets.toml` (para testar no seu computador; ignorado pelo git, permissão 600);
  5. copia para a área de transferência o texto de PRODUÇÃO, para você colar em
     Streamlit Cloud > seu app > Settings > Secrets.

Nada disso vai para o GitHub e nada é mostrado na tela.
"""
from __future__ import annotations

import getpass
import json
import os
import secrets
import subprocess
import sys
from pathlib import Path

PROJETO = "estudo-machine-learning"
URL_APP = "https://estudo-machine-learning.streamlit.app/oauth2callback"
URL_LOCAL = "http://localhost:8501/oauth2callback"
CAMPOS_FB = ["type", "project_id", "private_key_id", "private_key", "client_email", "client_id", "token_uri"]


def toml_str(v: str) -> str:
    return json.dumps(v, ensure_ascii=True)  # aspas e \n compatíveis com TOML


def montar(redirect_uri: str, cookie: str, cid: str, csec: str, sa: dict) -> str:
    linhas = [
        "[auth]",
        f"redirect_uri = {toml_str(redirect_uri)}",
        f"cookie_secret = {toml_str(cookie)}",
        f"client_id = {toml_str(cid)}",
        f"client_secret = {toml_str(csec)}",
        'server_metadata_url = "https://accounts.google.com/.well-known/openid-configuration"',
        "",
        "[firebase]",
    ]
    linhas += [f"{k} = {toml_str(str(sa[k]))}" for k in CAMPOS_FB]
    return "\n".join(linhas) + "\n"


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    caminho = Path(sys.argv[1]).expanduser()
    if not caminho.is_file():
        sys.exit(f"Arquivo não encontrado: {caminho}")
    sa = json.loads(caminho.read_text(encoding="utf-8"))
    faltam = [k for k in CAMPOS_FB if not sa.get(k)]
    if faltam or sa.get("type") != "service_account":
        sys.exit(f"Isto não parece uma chave de conta de serviço do Firebase (faltam: {faltam}).")
    if sa["project_id"] != PROJETO:
        sys.exit(f"A chave é do projeto {sa['project_id']!r}, mas o esperado é {PROJETO!r}.")

    cid = input("ID do cliente (termina com .apps.googleusercontent.com): ").strip()
    if not cid.endswith(".apps.googleusercontent.com"):
        sys.exit("Esse ID do cliente não parece correto.")
    csec = getpass.getpass("Segredo do cliente (não aparece ao digitar): ").strip()
    if len(csec) < 20:
        sys.exit("Esse segredo do cliente parece curto demais.")
    cookie = secrets.token_urlsafe(48)

    raiz = Path(__file__).resolve().parents[1]
    local = raiz / ".streamlit" / "secrets.toml"
    local.parent.mkdir(exist_ok=True)
    local.write_text(montar(URL_LOCAL, cookie, cid, csec, sa), encoding="utf-8")
    os.chmod(local, 0o600)
    print(f"✔ Gravei {local.relative_to(raiz)} (teste local; ignorado pelo git).")

    producao = montar(URL_APP, cookie, cid, csec, sa)
    try:
        subprocess.run(["pbcopy"], input=producao.encode(), check=True)
        print("✔ Copiei para a área de transferência o texto de PRODUÇÃO.")
        print("  Agora cole em: Streamlit Cloud > seu app > Settings > Secrets > Save.")
    except Exception:
        saida = raiz / ".streamlit" / "secrets.producao.toml"
        saida.write_text(producao, encoding="utf-8")
        os.chmod(saida, 0o600)
        print(f"! Não consegui usar a área de transferência; gravei {saida.relative_to(raiz)} (ignorado pelo git).")

    if input(f"\nApagar agora o arquivo da chave baixada ({caminho.name})? [s/N] ").strip().lower() == "s":
        caminho.unlink()
        print("✔ Arquivo da chave apagado.")
    else:
        print("Lembre-se de apagar esse arquivo depois: é uma credencial.")


if __name__ == "__main__":
    main()
