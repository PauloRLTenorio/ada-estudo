import numpy as np
import streamlit as st
from sklearn.datasets import make_classification
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline

from core import ml
from core.lesson import Card, Lesson, Q

CARDS = [
    Card("Todo modelo erra um pouco",
         "Um **modelo** é uma versão simplificada da realidade, boa o bastante para prever algo. "
         "Como é uma simplificação, ele **sempre erra um pouco**. E tudo bem: *“todos os modelos estão errados, mas alguns são úteis”*.\n\n"
         "Seu trabalho não é achar um modelo perfeito. É achar um que erre pouco **em casos que ele nunca viu**, "
         "porque é para isso que ele será usado.",
         destaque="Um bom modelo acerta bem em dados novos, não só nos que ele já conhece."),
    Card("Dois passos: treinar e avaliar",
         "1. **Treinar:** o modelo estuda os exemplos e ajusta suas regras.\n"
         "2. **Avaliar:** você mede o quanto ele acerta em exemplos que **não participaram do treino**.\n\n"
         "Se você avalia com os mesmos exemplos do treino, o resultado só mostra o quanto ele **decorou**, não o quanto aprendeu.",
         destaque="Treinar e avaliar nos mesmos dados é como corrigir a prova com o gabarito que o aluno decorou."),
    Card("Separar treino e teste",
         "Antes de qualquer coisa, **separe uma parte dos dados** (por exemplo 20% ou 30%) e guarde. Ela é o **conjunto de teste**. "
         "O resto é o **conjunto de treino**.\n\n"
         "Você treina só com o treino e olha o teste **uma vez, no final**, como se fosse a prova de verdade.\n\n"
         "Em problemas de classificação, peça a **estratificação** (`stratify=y`): ela mantém a mesma proporção de cada categoria nos dois conjuntos. "
         "Sem isso, o sorteio pode deixar quase todos os casos raros de um lado só.",
         tipo="dica",
         destaque="Teste é para olhar uma vez, no fim. Não use o teste para ficar ajustando o modelo."),
    Card("fit, transform e predict",
         "O **scikit-learn** é a biblioteca de Python que usaremos para modelos. Três verbos aparecem em tudo nela:\n\n"
         "- `fit(X, y)`: **aprende** algo com os dados. Num modelo, aprende as regras. Num padronizador, aprende a média e o desvio.\n"
         "- `transform(X)`: **aplica** o que foi aprendido para modificar os dados.\n"
         "- `predict(X)`: usa um modelo já treinado para **prever**.\n\n"
         "**Padronizar** é pôr as colunas numa mesma escala (por exemplo, subtrair a média e dividir pelo desvio), para que uma coluna em milhares "
         "não pese mais que uma coluna em unidades. Para isso é preciso `fit` (calcular média e desvio) e depois `transform` (aplicar a conta).",
         destaque="`fit` aprende. `transform` aplica. `predict` prevê."),
    Card("Vazamento de dados: espiar a prova",
         "**Vazamento** (data leakage) acontece quando **informação do teste entra no treino**, mesmo sem querer. É como o aluno ver a prova antes de estudar: a nota fica ótima, mas não vale nada.\n\n"
         "O caso mais comum: calcular a média de **todos** os dados para padronizar e só depois separar treino e teste. A média já “viu” o teste.\n\n"
         "A regra de ouro: **qualquer passo que aprende com os dados (`fit`) só pode olhar o treino.** "
         "No teste, só se aplica o que foi aprendido no treino (`transform` e `predict`).",
         tipo="cuidado",
         destaque="`fit` só no treino. No teste, só `transform` e `predict`."),
    Card("Escolher colunas também é “aprender”",
         "Às vezes você tem **centenas de colunas** e quer ficar só com as mais úteis. Existe um passo para isso, a **seleção de colunas** "
         "(no código, `SelectKBest`): ele olha a relação de cada coluna com a resposta e guarda as `k` melhores.\n\n"
         "Como esse passo **usa a resposta**, ele também é um `fit`. Se você escolhe as colunas com **todos** os dados antes de separar treino e teste, "
         "isso também é vazamento. No laboratório você vai ver o estrago.",
         tipo="cuidado"),
    Card("A receita que evita o erro: Pipeline",
         "Para não errar a ordem dos passos, o scikit-learn oferece o **`Pipeline`**. Você encadeia os passos (preparar os dados, depois o modelo) "
         "e ele aplica `fit` e `transform` do jeito certo, inclusive durante a validação. "
         "Vamos usar isso com calma na parada 13.",
         tipo="dica"),
]


@st.cache_data(show_spinner=False)
def _repetir_splits(tam_teste, reps, seed=0):
    X, y = make_classification(600, n_features=8, n_informative=4, flip_y=.08, class_sep=.9, random_state=1)
    acc = []
    for r in range(reps):
        Xt, Xe, yt, ye = train_test_split(X, y, test_size=tam_teste, stratify=y, random_state=seed + r)
        acc.append(LogisticRegression(max_iter=500).fit(Xt, yt).score(Xe, ye))
    return np.array(acc)


@st.cache_data(show_spinner="Repetindo o experimento…")
def _vazamento(n, p, k, reps=10):
    """Média de `reps` sorteios (uma única semente pode enganar)."""
    errado, certo = [], []
    for seed in range(reps):
        rng = np.random.default_rng(seed)
        X = rng.normal(size=(n, p)); y = rng.integers(0, 2, n)  # rótulos ALEATÓRIOS: não há nada para aprender
        sel = SelectKBest(f_classif, k=k).fit_transform(X, y)  # seleciona com TODOS os dados (vazamento)
        errado.append(cross_val_score(LogisticRegression(max_iter=500), sel, y, cv=5).mean())
        pipe = make_pipeline(SelectKBest(f_classif, k=k), LogisticRegression(max_iter=500))
        certo.append(cross_val_score(pipe, X, y, cv=5).mean())
    return float(np.mean(errado)), float(np.std(errado)), float(np.mean(certo)), float(np.std(certo))


def lab():
    t1, t2 = st.tabs(["📏 Quanto sobra para o teste?", "🕳️ Vazamento de dados"])
    with t1:
        st.markdown("Mesmos dados, dividido **40 vezes** de formas diferentes. A **acurácia** (a porcentagem de acertos) no teste muda a cada divisão, "
                    "e muda mais quando o teste é pequeno.")
        tam = st.slider("Fração reservada para teste", 0.05, 0.5, 0.2, 0.05, key="t102tam", help="0,2 significa 20% dos dados para o teste e 80% para o treino.")
        acc = _repetir_splits(tam, 40)
        f, ax = ml.fig(7, 3.4)
        ax.hist(acc, bins=14, color=ml.VERDE, alpha=.85, edgecolor="white")
        ax.axvline(acc.mean(), color=ml.AMBAR, lw=2.2, label=f"média {acc.mean():.3f}")
        ax.set_xlim(.6, 1); ax.set_xlabel("acurácia no teste"); ax.set_ylabel("nº de divisões"); ax.legend()
        ml.mostrar(f)
        c1, c2 = st.columns(2)
        c1.metric("Variação (desvio-padrão)", f"{acc.std():.3f}")
        c2.metric("Pior e melhor divisão", f"{acc.min():.2f} – {acc.max():.2f}")
        st.caption("Um teste muito pequeno dá uma nota instável; um teste muito grande tira exemplos do treino. "
                   "A validação cruzada (parada 8) resolve esse dilema.")
    with t2:
        st.markdown(
            "Aqui os rótulos são **sorteados**: não existe padrão algum a aprender, então o certo é acertar ~50% (média de 10 sorteios). "
            "Veja o que acontece quando escolhemos as melhores colunas usando **todos** os dados antes de validar."
        )
        c1, c2, c3 = st.columns(3)
        n = c1.slider("Linhas", 60, 300, 100, 20, key="t102n", help="Quantos exemplos existem.")
        p = c2.slider("Colunas (só ruído)", 100, 2000, 1000, 100, key="t102p", help="Quantas características existem. Todas são sorteio, sem significado.")
        k = c3.slider("Colunas escolhidas", 5, 50, 10, 5, key="t102k", help="Quantas das melhores colunas o passo de seleção guarda.")
        errado, de, certo, dc = _vazamento(n, p, k)
        a, b = st.columns(2)
        a.metric("❌ Seleção ANTES de separar", f"{errado:.0%}", f"± {de:.0%}", delta_color="off", help="Vazamento: a seleção já viu os rótulos de todo mundo")
        b.metric("✅ Seleção DENTRO do pipeline", f"{certo:.0%}", f"± {dc:.0%}", delta_color="off", help="A seleção só enxerga o treino de cada rodada")
        st.warning("Com vazamento o modelo parece ótimo mesmo com dados que não significam nada. "
                   "O mesmo vale para padronização, imputação, balanceamento… tudo que usa `fit`.")


LESSON = Lesson(
    id="modelar-na-pratica", trilha="t1", num=2, parte="Parte 1 · Primeiros passos",
    titulo="Modelar na prática: treino, teste e o cuidado com vazamentos",
    ideia="Um modelo só é bom se for bem avaliado — e isso começa em como você separa e prepara os dados.",
    duracao="12 min", cards=CARDS, lab=lab, lab_titulo="Laboratório",
    lab_objetivo='Há dois experimentos, em abas.\n\n- **Aba 1 (Quanto sobra para o teste?):** o mesmo conjunto de dados é dividido 40 vezes, cada vez de um jeito. Mexa no controle *Fração reservada para teste* (quanto dos dados vai para o teste) e veja como a nota varia.\n- **Aba 2 (Vazamento de dados):** os dados são só **sorteio**, sem padrão nenhum. Então o modelo só poderia acertar ~50%. Os controles dizem quantas linhas e colunas existem e quantas colunas são escolhidas.',
    lab_observe='- **Aba 1:** com pouco teste (5%), as notas se espalham muito. Com mais teste, ficam mais juntas. Mas quanto mais dados no teste, menos sobram para treinar. É um equilíbrio.\n- **Aba 2:** o lado ❌ (escolher colunas antes de separar) mostra uma nota **bem acima de 50%**, em dados que não significam nada. Isso é o vazamento criando uma ilusão. O lado ✅ (escolha dentro do pipeline) fica perto de 50%, que é a verdade.',
    quiz=[
        Q("Para que serve o conjunto de teste?",
          ["Treinar o modelo mais rápido", "Estimar o desempenho em dados que o modelo nunca viu",
           "Escolher o algoritmo", "Remover valores nulos"], 1,
          "O teste simula dados futuros. Por isso ele não pode participar do treino nem das escolhas do modelo."),
        Q("Você precisa padronizar as colunas (calcular média e desvio). Em quais dados o `fit` deve ser feito?",
          ["Em todos os dados, antes de separar", "Só no conjunto de treino", "Só no conjunto de teste", "Tanto faz"], 1,
          "O `fit` aprende a média e o desvio. Se ele vir o teste, há vazamento. Depois, o `transform` aplica no treino e no teste."),
        Q("Qual prática causa vazamento de dados?",
          ["Padronizar com a média de TODO o conjunto antes de dividir", "Usar `stratify=y`",
           "Fixar `random_state`", "Aplicar `transform` no teste com o padronizador ajustado no treino"], 0,
          "A média de todo o conjunto inclui informação do teste. O padronizador deve aprender só com o treino."),
        Q("Por que um conjunto de teste muito pequeno é um problema?",
          ["Deixa o modelo mais lento", "A nota fica instável: depende de quais poucos exemplos caíram nele",
           "Ele deixa de ser aleatório", "O modelo erra mais"], 1,
          "Poucos exemplos dão uma nota que muda muito de um sorteio para outro."),
    ],
    codigo='''
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

# Dados de exemplo: X são as características e y é a resposta
X, y = make_classification(600, n_features=8, random_state=1)

# 1) Separar treino e teste ANTES de qualquer fit (stratify mantém a proporção das categorias)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=0)

# 2) O padronizador aprende (fit) só com o treino. Depois transforma os dois
escala = StandardScaler().fit(X_tr)
X_tr_s, X_te_s = escala.transform(X_tr), escala.transform(X_te)

# 3) Treinar com o treino e avaliar no teste, que o modelo nunca viu
modelo = LogisticRegression().fit(X_tr_s, y_tr)
print("acurácia no teste:", modelo.score(X_te_s, y_te))
''',
)
