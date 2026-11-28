"""Descobre as paradas em lessons/ e organiza as trilhas. Para criar uma parada nova basta
adicionar um arquivo lessons/t1_NN_nome.py (ou t2_NN_...) que exponha LESSON = Lesson(...)."""
from __future__ import annotations

import importlib
import pkgutil

import lessons as pacote
from core.lesson import Lesson

TRILHAS = {
    "t1": {
        "nome": "Trilha 1 · Do zero ao primeiro modelo completo",
        "curto": "Trilha 1",
        "curso": "Fundamentos, regressão, classificação, árvores, ensembles e hiperparâmetros",
        "resumo": "Da pergunta “o que é aprender com dados?” até um modelo de classificação validado, "
                  "ajustado e pronto para prever.",
    },
    "t2": {
        "nome": "Trilha 2 · Modelos avançados, redes neurais e dados não estruturados",
        "curto": "Trilha 2",
        "curso": "SVM, clusterização, redes neurais, imagens e áudio",
        "resumo": "De SVM e clusterização até redes neurais, imagens e áudio — terminando em um "
                  "reconhecedor de comandos sonoros.",
    },
}


def carregar() -> dict[str, list[Lesson]]:
    por_trilha: dict[str, list[Lesson]] = {k: [] for k in TRILHAS}
    for m in sorted(pkgutil.iter_modules(pacote.__path__), key=lambda x: x.name):
        if not (m.name.startswith("t1_") or m.name.startswith("t2_")):
            continue
        mod = importlib.import_module(f"lessons.{m.name}")
        les = getattr(mod, "LESSON", None)
        if les is not None:
            por_trilha[les.trilha].append(les)
    for k in por_trilha:
        por_trilha[k].sort(key=lambda l: l.num)
    return por_trilha
