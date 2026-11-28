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
    Card("Um modelo é uma aproximação",
         "Um **modelo** é uma versão simplificada da realidade, boa o bastante para prever ou explicar algo. "
         "Ele sempre erra um pouco — e tudo bem. A frase clássica resume: *“todos os modelos estão errados, mas alguns são úteis”*.\n\n"
         "Seu trabalho não é achar o modelo perfeito; é achar um que erre pouco **em dados que ele nunca viu**."),
    Card("O ciclo de modelagem tem dois passos",
         "1. **Construir**: escolher o algoritmo e **treinar** (deixar os parâmetros se ajustarem aos dados).\n"
         "2. **Avaliar**: medir o desempenho em dados **que não participaram do treino**.\n\n"
         "Se você só avalia onde treinou, o resultado mede memória, não aprendizado.",
         destaque="Treinar e avaliar nos mesmos dados é como corrigir a prova com o gabarito que o aluno decorou."),
    Card("Separar treino e teste",
         "Antes de qualquer coisa, reserve uma parte dos dados (por exemplo 20–30%) como **teste**. "
         "Você treina com o resto e só olha o teste no final, para estimar como o modelo se sairia no mundo real.\n\n"
         "Em classificação, use **estratificação** (`stratify=y`) para manter a proporção das classes nos dois lados.",
         tipo="dica"),
    Card("fit, transform e predict",
         "Três verbos aparecem em todo o scikit-learn:\n\n"
         "- `fit(X, y)` — **aprende** algo com os dados (os coeficientes de um modelo, a média e o desvio de um escalador…).\n"
         "- `transform(X)` — **aplica** o que foi aprendido para modificar os dados (ex.: padronizar).\n"
         "- `predict(X)` — usa um modelo já treinado para **prever**.\n\n"
         "`fit_transform` é só `fit` seguido de `transform`, no mesmo conjunto."),
    Card("Vazamento de dados (data leakage)",
         "Vazamento acontece quando **informação do teste entra no treino**, mesmo sem querer. O caso mais comum: "
         "calcular média e desvio de **todo** o conjunto para padronizar, e só depois separar treino e teste.\n\n"
         "A regra de ouro: **qualquer passo que aprende com os dados (`fit`) só pode ver o treino**. "
         "No teste, apenas `transform` com o que foi aprendido no treino.",
         tipo="cuidado",
         destaque="`fit` só no treino. No teste, só `transform` e `predict`."),
    Card("Quando o processo vira uma receita",
         "Para não errar essa ordem, o scikit-learn oferece o **`Pipeline`**: você encadeia pré-processamento e modelo, "
         "e ele cuida de aplicar `fit` e `transform` do jeito certo — inclusive dentro da validação cruzada. "
         "Você verá isso em detalhe na parada 13.",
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
        st.markdown("Mesmos dados, dividido **40 vezes** de formas diferentes. A nota no teste muda a cada divisão — "
                    "e muda mais quando o teste é pequeno.")
        tam = st.slider("Fração reservada para teste", 0.05, 0.5, 0.2, 0.05, key="t102tam")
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
        n = c1.slider("Linhas", 60, 300, 100, 20, key="t102n")
        p = c2.slider("Colunas (só ruído)", 100, 2000, 1000, 100, key="t102p")
        k = c3.slider("Colunas escolhidas", 5, 50, 10, 5, key="t102k")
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
    quiz=[
        Q("Para que serve o conjunto de teste?",
          ["Treinar o modelo mais rápido", "Estimar o desempenho em dados que o modelo nunca viu",
           "Escolher o algoritmo", "Remover valores nulos"], 1,
          "O teste simula dados futuros; por isso não pode participar do treino nem das escolhas do modelo."),
        Q("O que faz `scaler.fit(X_treino)`?",
          ["Padroniza o teste", "Calcula média e desvio (ou mín/máx) usando só o treino",
           "Treina o modelo final", "Prevê o alvo"], 1,
          "`fit` aprende os parâmetros da transformação; depois `transform` os aplica."),
        Q("Qual prática causa vazamento de dados?",
          ["Padronizar com a média de TODO o conjunto antes de dividir", "Usar `stratify=y`",
           "Fixar `random_state`", "Aplicar `transform` no teste com o escalador do treino"], 0,
          "A média de todo o conjunto inclui informação do teste. Ajuste o escalador só no treino."),
        Q("Por que um teste muito pequeno é um problema?",
          ["Deixa o modelo mais lento", "A nota fica instável: depende muito de quais poucos exemplos caíram nele",
           "Ele deixa de ser aleatório", "Aumenta o viés do modelo"], 1,
          "Poucos exemplos → estimativa ruidosa do desempenho."),
    ],
    codigo='''
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

X, y = make_classification(600, n_features=8, random_state=1)

# 1) separar ANTES de qualquer fit
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=0)

# 2) fit só no treino; transform nos dois
escala = StandardScaler().fit(X_tr)
X_tr_s, X_te_s = escala.transform(X_tr), escala.transform(X_te)

# 3) treinar e avaliar
modelo = LogisticRegression().fit(X_tr_s, y_tr)
print("acurácia no teste:", modelo.score(X_te_s, y_te))
''',
)
