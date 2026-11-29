# Estudo de Machine Learning

> **Do primeiro conceito ao modelo funcionando.**
> Duas trilhas, em ordem progressiva, para estudar (ou rever) Machine Learning, Redes Neurais e Dados Não Estruturados: cartões curtos para entender, laboratórios para mexer e simular, quiz para fixar e código para levar.

🔗 **App online:** https://estudo-machine-learning.streamlit.app

Um app [Streamlit](https://streamlit.io) feito para **estudo e revisão** de Machine Learning, do zero até redes neurais, imagens e áudio.

## O que é

| Trilha | Conteúdo | Paradas |
|---|---|---|
| **Trilha 1 · Do zero ao primeiro modelo completo** | Fundamentos, regressão, classificação, árvores, ensembles e hiperparâmetros | 15 |
| **Trilha 2 · Modelos avançados, redes neurais e dados não estruturados** | SVM, clusterização, redes neurais, imagens e áudio | 16 |

Cada **parada** tem quatro seções: **Cartões** (a ideia em pedaços pequenos), **Laboratório** (simulações interativas), **Quiz** e **Código** (o mínimo para reproduzir).

**Trilha 1** — o que é ML · modelar na prática (treino, teste, vazamento) · regressão linear · viés e variância · regularização e escala · regressão logística · métricas · validação cruzada · dados desbalanceados (SMOTE) · KNN (e Naive Bayes) · árvores de decisão · ensembles · pipeline e hiperparâmetros · **projeto de ponta a ponta** · **simulador livre** que gera o código do modelo que você montar.

**Trilha 2** — SVM · boosting · PCA e clusterização · K-means · DBSCAN · agrupamento hierárquico · redes neurais (do neurônio ao MLP) · regularização de redes · CNNs · transfer learning · RNN/LSTM/atenção/Transformers · imagens digitais · filtros e bordas · ML com imagens (HOG × pixels) · áudio (espectrograma, MFCC) · **projeto final: reconhecedor de comandos sonoros**.

## Rodar no seu computador

```bash
git clone https://github.com/PauloRLTenorio/estudo-machine-learning && cd estudo-machine-learning
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Abra http://localhost:8501. Não há banco de dados, chaves de API nem downloads: os dados vêm do próprio scikit-learn ou são gerados na hora.

## Progresso salvo (opcional)

Quem quiser pode **entrar com o Google** para guardar quais paradas concluiu. Sem entrar, nada é salvo. Só a lista de paradas é gravada (sem nome, e-mail nem foto), num Firestore acessado apenas pelo servidor do app, e dá para apagar tudo pela barra lateral. Como configurar: [docs/PROGRESSO.md](docs/PROGRESSO.md).

## Testar e validar

```bash
python tests/test_paginas.py          # renderiza cada parada, em cada seção, e responde os quizzes
python -m pytest tests/test_progresso.py -q   # progresso na nuvem (banco de mentira)
python scripts/validar.py             # estrutura das paradas e verificação de privacidade/direitos
```

## Como foi feito

Python + Streamlit (`st.navigation`), scikit-learn, scipy, scikit-image e matplotlib. Sem JavaScript próprio. O áudio é sintético (numpy/scipy), com mel e MFCC implementados em `core/audio.py`.

```
app.py                  ponto de entrada e navegação
core/                   tema (CSS), visualizador de paradas, ferramentas de ML e de áudio
lessons/                uma parada por arquivo (t1_NN_*.py, t2_NN_*.py)
tests/                  testes ponta a ponta (AppTest)
scripts/validar.py      validador de conteúdo, fontes e privacidade
docs/                   COMO-EDITAR.md
```

Veja **[docs/COMO-EDITAR.md](docs/COMO-EDITAR.md)** para criar ou alterar uma parada.

## Direitos e cuidados

- Todo o conteúdo foi escrito **em palavras próprias** e os exemplos são originais. Não há textos, notebooks, datasets ou slides de terceiros neste repositório.
- Os dados dos laboratórios são **públicos** (conjuntos do scikit-learn) ou **sintéticos**.
- Alguns experimentos usam bases públicas de saúde (tumores de mama, diabetes) **apenas para estudo**: nada aqui é instrumento de diagnóstico.
- Sem anúncios nem rastreamento. Sem entrar, nada é gravado. Entrando (opcional), só a lista de paradas concluídas é guardada, e pode ser apagada a qualquer momento.
- Projeto independente, sem fins lucrativos.
