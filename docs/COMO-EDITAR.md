# Como editar e manter o Estudo de Machine Learning

O app é Python puro com Streamlit. Cada parada é **um arquivo** em `lessons/`; o app descobre sozinho as paradas novas.

## Rodar e testar

```bash
source .venv/bin/activate
streamlit run app.py                    # http://localhost:8501 (recarrega ao salvar)
python tests/test_paginas.py            # todas as paradas × seções × estados do laboratório × quiz
python tests/test_paginas.py t2-1       # só as paradas cujo id contém “t2-1”
python scripts/validar.py               # estrutura das paradas e verificação de privacidade/direitos
```

## Onde está cada coisa

| Arquivo | O que faz |
|---|---|
| `app.py` | Navegação (`st.navigation`), barra lateral de progresso, página inicial |
| `core/registry.py` | Descobre `lessons/t1_*.py` e `t2_*.py`, define os nomes das trilhas |
| `core/lesson.py` | Modelo `Lesson`/`Card`/`Q` e o visualizador (cartões, laboratório, quiz, código) |
| `core/home.py` | Página inicial (mapa das paradas por parte) |
| `core/theme.py` | CSS do app (cores, cartões, chips). Tema base em `.streamlit/config.toml` |
| `core/ml.py` | Gráficos, dados 2D de exemplo, região de decisão e uma rede neural didática em numpy |
| `core/audio.py` | Sons sintéticos, espectrograma, filtros mel e MFCC |
| `lessons/*.py` | O conteúdo: **uma parada por arquivo** |
| `scripts/validar.py` | Valida o conteúdo e a privacidade do repositório |

## Criar uma parada nova

Crie `lessons/t1_16_meu_assunto.py` (ou `t2_NN_...`). O número do arquivo é só para ordenar; o que vale é `num=` dentro dele (sem buracos).

```python
import streamlit as st
from core import ml
from core.lesson import Card, Lesson, Q

CARDS = [
    Card("Título curto", "Texto em Markdown (aceita **negrito**, listas e $LaTeX$).",
         tipo="ideia",                       # ideia | cuidado | dica | formula
         destaque="Frase curta para levar"), # opcional
    # ... de 5 a 8 cartões
]

def lab():
    x = st.slider("Parâmetro", 1, 10, 3, key="t116x")   # sempre key= com o id da parada
    fig, ax = ml.fig()
    ax.plot(range(x))
    ml.mostrar(fig)

LESSON = Lesson(
    id="meu-assunto", trilha="t1", num=16, parte="Parte 6 · Algo novo",
    titulo="Meu assunto", ideia="Uma frase que resume a parada.", duracao="15 min",
    cards=CARDS, lab=lab,
    lab_objetivo="O que você vai descobrir + o que cada controle faz (aparece antes do laboratório).",
    lab_observe="O que olhar no resultado e o que concluir (aparece depois).",
    quiz=[Q("Pergunta?", ["A", "B", "C"], correta=1, explicacao="Por que B.")],
    codigo="print('exemplo mínimo que o leitor possa copiar e rodar')",
)
```

Depois rode `python tests/test_paginas.py t1-16` e `python scripts/validar.py`.

### Regras que o validador confere

- ids únicos; `num` sem buracos na trilha; as partes de uma trilha aparecem em blocos contíguos;
- pelo menos 4 cartões, 3 perguntas e um código de exemplo válido;
- o repositório público **não** contém notebooks/CSVs/zips/PDFs, dados pessoais nem referências à origem do material de estudo;
- (só no seu computador) se existir a pasta privada `_trabalho/` com um mapa de fontes (`_trabalho/fontes.json`), confere que cada fonte existe no material original. Essa pasta é ignorada pelo git e nunca é publicada.

### Dicas para laboratórios

- Use **`key=`** em todo widget, com um prefixo da parada (`t116...`), para não colidir com outras páginas.
- Use `st.cache_data` para o que for pesado e dependa só de parâmetros simples.
- `st.tabs` renderiza **todas** as abas a cada interação; não coloque `return` no meio do laboratório (isso corta as abas seguintes). Para treinos lentos, use um passo selecionável (`st.segmented_control`), como em `t1_14` e `t2_16`.
- Se o laboratório tem passos/abas controlados por `session_state`, liste-os em `estados_teste=[{"chave": "valor"}, ...]` para os testes exercitarem todos.
- **Confira cada frase numérica das legendas contra o que o código realmente produz** (rode o experimento). Durante a construção, três legendas minhas estavam erradas (transfer learning, vazamento com uma só semente, Naive Bayes em círculos) e só os números mostraram.
- Dados: prefira conjuntos do scikit-learn ou sintéticos. Nunca copie datasets nem textos de materiais de terceiros.

## Regras de ouro do conteúdo

1. **Palavras próprias.** Explique a ideia; não copie parágrafos, notebooks nem dados de terceiros.
2. **Fidelidade.** Não afirme o que não foi verificado; quando o experimento surpreender, mostre a surpresa (como na parada de transfer learning).
3. **Progressão.** Cada parada deve se apoiar nas anteriores; os cartões vão do intuitivo ao técnico.
4. **Saúde e finanças** só como exemplo didático, com aviso.
5. **Promessas verdadeiras.** Hoje: sem rastreamento, sem cookies, sem envio de dados. Se isso mudar, ajuste os textos.

## Publicar (Streamlit Community Cloud)

1. O repositório precisa ser **público** (no plano gratuito) e conter `app.py`, `requirements.txt`, `core/`, `lessons/` e `.streamlit/config.toml`.
2. Em [share.streamlit.io](https://share.streamlit.io): *Create app* → escolha o repositório, a branch `main` e o arquivo `app.py`.
3. A cada `git push`, o app é atualizado sozinho.
4. Antes de publicar: `python tests/test_paginas.py && python scripts/validar.py`.

## Padrão de escrita (para quem nunca estudou)

- Cada termo técnico é explicado **na primeira vez que aparece**, com um exemplo do dia a dia.
- O laboratório e o quiz só usam o que os cartões já ensinaram (ou paradas anteriores).
- Todo laboratório tem `lab_objetivo` (o que vai descobrir e o que cada controle faz) e `lab_observe` (o que olhar e concluir). O validador exige os dois.
- Frases curtas; um cartão, uma ideia; o destaque ("Para levar") resume em uma linha.

## Laboratório guiado (parada 1)

Um laboratório pode dispensar as caixas "o que você vai descobrir" e "o que observar" quando ele mesmo explica o que fazer
(pergunta, tabela, passos "recebe / aprende / devolve" e "experimente"). Para isso, use `lab_guiado=True` em `Lesson(...)`.
O código do laboratório da parada 1 fica em `lessons/_t1_01_laboratorio.py` (o `_` no começo faz o registro ignorar o arquivo como parada).

- Os mesmos 150 alunos (inventados) servem para regressão, classificação e agrupamento; o robô e o tesouro ilustram o reforço.
- As figuras usam `matplotlib.figure.Figure` (sem o estado global do `pyplot`), o que é mais seguro com várias pessoas usando o app juntas.
- Textos que citam números (ex.: "40 tentativas") devem ser calculados ou evitados: o resultado pode variar entre versões do NumPy.

## Fluxo de desenvolvimento

- A branch `desenvolvimento` guarda mudanças ainda não aprovadas. Ela tem um app próprio no Streamlit Cloud (endereço com
  "desenvolvimento"), que mostra o aviso "Versão de desenvolvimento" (detectado pelo endereço, sem segredos).
- A branch `main` é a produção (o app em que a pessoa estuda). Só entra em `main` o que foi aprovado.
- Localmente: `git worktree add ../ada-estudo-dev desenvolvimento` cria uma pasta separada para a branch, sem mexer na `main`.
