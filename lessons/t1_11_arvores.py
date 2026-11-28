import numpy as np
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, export_text

from core import ml
from core.lesson import Card, Lesson, Q

CARDS = [
    Card("Um jogo de perguntas",
         "Uma **árvore de decisão** classifica fazendo perguntas de sim/não sobre as variáveis, uma de cada vez — como o jogo “20 perguntas”. "
         "Cada resposta leva a um novo ramo, até chegar a uma conclusão.\n\n"
         "Vocabulário: **raiz** (primeira pergunta), **nó interno** (pergunta no meio), **folha** (resposta final), **profundidade** (quantas perguntas em sequência)."),
    Card("Como ela escolhe as perguntas: impureza",
         "Um nó é **puro** quando só tem uma classe. A árvore procura, a cada passo, a pergunta (variável + limiar) que mais **reduz a impureza**. "
         "Duas medidas usuais, com $p_k$ a proporção da classe $k$ no nó:\n\n"
         "$$Gini=1-\\sum_k p_k^2 \\qquad\\qquad Entropia=-\\sum_k p_k\\log_2 p_k$$\n\n"
         "Ambas valem 0 quando o nó é puro e são máximas quando as classes estão misturadas igualmente. Na prática, dão árvores muito parecidas.", tipo="formula"),
    Card("Crescer sem limite = decorar",
         "Se você deixa a árvore crescer até todas as folhas ficarem puras, ela **memoriza o treino** (uma folha por exemplo, no limite). "
         "Árvores profundas têm **variância alta**: pequenas mudanças nos dados mudam a árvore inteira.",
         tipo="cuidado", destaque="Árvore sem limites quase sempre sobreajusta."),
    Card("Freios: hiperparâmetros",
         "- `max_depth`: profundidade máxima.\n- `min_samples_split`: mínimo de exemplos para um nó poder dividir.\n"
         "- `min_samples_leaf`: mínimo de exemplos em cada folha.\n- `max_leaf_nodes`: máximo de folhas.\n"
         "- `ccp_alpha`: poda por custo-complexidade.\n- `criterion`: `gini` ou `entropy`.\n\n"
         "Eles limitam a complexidade; os melhores valores vêm de busca com validação cruzada (parada 13).", tipo="dica"),
    Card("Árvores para regressão",
         "Quando o alvo é numérico, cada folha prevê a **média** dos alvos dos exemplos que caíram nela, e a divisão é escolhida para reduzir a **variância (MSE)** dentro das folhas. "
         "O resultado é uma função em **degraus**: não extrapola além do que viu e não é suave.", tipo="ideia"),
    Card("Prós e contras",
         "**Prós**: fáceis de explicar (dá para desenhar), não exigem escala, lidam com variáveis numéricas e categóricas, capturam não-linearidades e interações.\n\n"
         "**Contras**: instáveis, tendem ao overfitting, fronteiras sempre **perpendiculares aos eixos** e dão nota inferior à de métodos combinados. "
         "A solução natural é juntar muitas árvores — a próxima parada.", tipo="dica"),
]


def lab():
    t1, t2, t3 = st.tabs(["🌳 Fronteira e profundidade", "🧮 Impureza (Gini × Entropia)", "📈 Árvore de regressão"])
    with t1:
        a, b, c, d = st.columns(4)
        nome = a.selectbox("Dados", ml.DATASETS_2D, index=0, key="t111d")
        prof = b.slider("max_depth", 1, 15, 3, key="t111p")
        leaf = c.slider("min_samples_leaf", 1, 40, 1, key="t111l")
        crit = d.selectbox("criterion", ["gini", "entropy"], key="t111c")
        X, y = ml.dados2d(nome, 300, .35)
        Xt, Xe, yt, ye = train_test_split(X, y, test_size=.3, stratify=y, random_state=1)
        m = DecisionTreeClassifier(max_depth=prof, min_samples_leaf=leaf, criterion=crit, random_state=0).fit(Xt, yt)
        f, ax = ml.fig(6.6, 4.4)
        ml.fronteira(ax, m, X, y, titulo=f"Árvore — treino {m.score(Xt, yt):.0%} · teste {m.score(Xe, ye):.0%}")
        ml.mostrar(f)
        k1, k2, k3 = st.columns(3)
        k1.metric("Profundidade real", m.get_depth()); k2.metric("Folhas", m.get_n_leaves()); k3.metric("Diferença treino–teste", f"{m.score(Xt, yt) - m.score(Xe, ye):+.0%}")
        with st.expander("Ver as regras da árvore (texto)"):
            st.code(export_text(m, feature_names=["x1", "x2"], max_depth=4), language="text")
        st.caption("Repare nos retângulos: fronteiras sempre paralelas aos eixos. Com profundidade alta e folhas pequenas, treino ≈ 100% e teste cai.")
    with t2:
        p = st.slider("Proporção da classe 1 no nó", 0.0, 1.0, 0.5, 0.01, key="t112p")
        ps = np.linspace(0.001, .999, 300)
        gini = 2 * ps * (1 - ps); ent = -(ps * np.log2(ps) + (1 - ps) * np.log2(1 - ps))
        f, ax = ml.fig(7, 3.6)
        ax.plot(ps, gini, color=ml.VERDE, lw=2.6, label="Gini"); ax.plot(ps, ent, color=ml.AMBAR, lw=2.6, label="Entropia")
        g_ = 2 * p * (1 - p); e_ = 0 if p in (0, 1) else -(p * np.log2(p) + (1 - p) * np.log2(1 - p))
        ax.scatter([p, p], [g_, e_], color=[ml.VERDE, ml.AMBAR], s=110, zorder=5, edgecolor="white")
        ax.set_xlabel("proporção da classe 1"); ax.set_ylabel("impureza"); ax.legend()
        ml.mostrar(f)
        c1, c2 = st.columns(2)
        c1.metric("Gini", f"{g_:.3f}"); c2.metric("Entropia (bits)", f"{e_:.3f}")
        st.markdown("**Exemplo de ganho:** um nó com 50% de cada classe (Gini = 0,5) é dividido em dois filhos: "
                    "um com 90% da classe 1 e outro com 10%. A impureza ponderada dos filhos é 0,18 — um ganho de **0,32**. "
                    "A árvore escolhe a divisão com maior ganho.")
    with t3:
        a, b, c = st.columns(3)
        prof = a.slider("max_depth", 1, 12, 3, key="t113p")
        leaf = b.slider("min_samples_leaf", 1, 20, 1, key="t113l")
        ruido = c.slider("Ruído", 0.05, 0.6, 0.2, 0.05, key="t113r")
        r = np.random.default_rng(4)
        x = np.sort(r.uniform(0, 6, 120)); y = np.sin(x) + r.normal(0, ruido, 120)
        m = DecisionTreeRegressor(max_depth=prof, min_samples_leaf=leaf, random_state=0).fit(x[:, None], y)
        xs = np.linspace(0, 6, 400)
        f, ax = ml.fig(7, 3.8)
        ax.scatter(x, y, s=18, color=ml.VERDE, edgecolor="white", zorder=3)
        ax.plot(xs, np.sin(xs), color=ml.CINZA, ls="--", label="verdade"); ax.plot(xs, m.predict(xs[:, None]), color=ml.AMBAR, lw=2.6, label="árvore")
        ax.legend(); ml.mostrar(f)
        st.caption("A previsão é uma escada: cada degrau é a média de uma folha. Profundidade alta com folhas de 1 exemplo persegue o ruído.")


LESSON = Lesson(
    id="arvores", trilha="t1", num=11, parte="Parte 4 · Modelos clássicos",
    titulo="Árvores de decisão",
    ideia="Um modelo que decide fazendo perguntas simples — fácil de explicar, fácil de sobreajustar.",
    duracao="16 min", cards=CARDS, lab=lab, lab_titulo="Laboratório",
    quiz=[
        Q("Um nó com Gini = 0 é…", ["Totalmente misto", "Puro (só uma classe)", "A raiz", "Inválido"], 1, "Impureza zero significa que todos os exemplos do nó são da mesma classe."),
        Q("O que acontece com uma árvore sem limite de profundidade?",
          ["Subajusta", "Tende a decorar o treino (overfitting)", "Fica mais interpretável", "Não roda"], 1, "Ela cresce até isolar quase cada exemplo."),
        Q("As fronteiras de decisão de uma árvore são…",
          ["Sempre curvas suaves", "Paralelas aos eixos (retângulos)", "Circulares", "Aleatórias"], 1, "Cada divisão usa um limiar em uma única variável."),
        Q("Qual algoritmo dispensa a padronização das variáveis?", ["KNN", "SVM", "Árvore de decisão", "Regressão Ridge"], 2,
          "As divisões comparam uma variável com um limiar; a escala não muda a ordem dos valores."),
    ],
    codigo='''
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text

d = load_breast_cancer()
X_tr, X_te, y_tr, y_te = train_test_split(d.data, d.target, stratify=d.target, random_state=0)

livre = DecisionTreeClassifier(random_state=0).fit(X_tr, y_tr)
podada = DecisionTreeClassifier(max_depth=3, min_samples_leaf=5, random_state=0).fit(X_tr, y_tr)
print("sem limite  treino/teste:", livre.score(X_tr, y_tr), round(livre.score(X_te, y_te), 3))
print("max_depth=3 treino/teste:", round(podada.score(X_tr, y_tr), 3), round(podada.score(X_te, y_te), 3))
print(export_text(podada, feature_names=list(d.feature_names)))
''',
)
