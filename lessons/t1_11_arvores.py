import numpy as np
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, export_text

from core import ml
from core.lesson import Card, Lesson, Q

CARDS = [
    Card("Um jogo de perguntas",
         "Uma **árvore de decisão** classifica fazendo perguntas de sim/não sobre as colunas, uma de cada vez, como o jogo “20 perguntas”. "
         "Cada resposta leva a um novo ramo, até chegar a uma conclusão.\n\n"
         "Exemplo: *o cliente tem mais de 30 anos?* Se sim, *a renda passa de 5 mil?* Se sim, “aprova”.\n\n"
         "Vocabulário: **raiz** (a primeira pergunta), **nó interno** (uma pergunta no meio), **folha** (a resposta final) e **profundidade** (quantas perguntas em sequência).",
         destaque="A árvore é uma sequência de perguntas simples."),
    Card("Como ela escolhe as perguntas: impureza",
         "Um nó é **puro** quando todos os exemplos que caíram nele são da mesma classe. A árvore procura, a cada passo, a pergunta (coluna + valor de corte) "
         "que mais **reduz a impureza**, ou seja, que deixa os grupos mais “limpos”.\n\n"
         "Duas medidas usuais, em que $p_k$ é a proporção da classe $k$ no nó:\n\n"
         "$$Gini=1-\\sum_k p_k^2 \\qquad\\qquad Entropia=-\\sum_k p_k\\log_2 p_k$$\n\n"
         "As duas valem **0 quando o nó é puro** e são **máximas quando as classes estão 50% e 50%**. Na prática, dão árvores muito parecidas. "
         "O **ganho** de uma pergunta é a impureza antes menos a impureza (ponderada) dos filhos.", tipo="formula"),
    Card("Crescer sem limite é decorar",
         "Se você deixa a árvore crescer até todas as folhas ficarem puras, ela **decora o treino** (no limite, uma folha por exemplo). "
         "Árvores profundas têm **variância alta**: pequenas mudanças nos dados mudam a árvore inteira (parada 4).",
         tipo="cuidado", destaque="Árvore sem limites quase sempre faz overfitting."),
    Card("Os freios: hiperparâmetros",
         "Para segurar a árvore, você escolhe **hiperparâmetros** (botões definidos antes do treino):\n\n"
         "- `max_depth`: profundidade máxima.\n"
         "- `min_samples_split`: mínimo de exemplos para um nó poder se dividir.\n"
         "- `min_samples_leaf`: mínimo de exemplos em cada folha.\n"
         "- `max_leaf_nodes`: máximo de folhas.\n"
         "- `criterion`: `gini` ou `entropy`.\n\n"
         "Os melhores valores vêm de uma busca com validação cruzada (parada 13).", tipo="dica"),
    Card("Árvores para regressão",
         "Quando o alvo é um número, cada folha prevê a **média** dos valores dos exemplos que caíram nela. "
         "O resultado é uma função em **degraus**, como uma escada: ela não é suave e **não extrapola** além do que viu.", tipo="ideia"),
    Card("Ler a árvore como regras",
         "Uma grande vantagem: dá para **ler** o que a árvore aprendeu, em forma de regras “se… então”. No laboratório há uma caixa “Ver as regras da árvore”. "
         "Cada linha é uma pergunta, e as folhas mostram a classe prevista.", tipo="dica"),
    Card("Prós e contras",
         "**Prós:** fáceis de explicar (dá para desenhar), **não exigem padronização**, aceitam colunas numéricas e de categorias, capturam relações curvas e combinações.\n\n"
         "**Contras:** instáveis, tendem ao overfitting, as fronteiras são sempre **retas paralelas aos eixos**, e costumam perder para métodos combinados. "
         "A solução natural é juntar muitas árvores, na próxima parada.", tipo="dica"),
]


def lab():
    t1, t2, t3 = st.tabs(["🌳 Fronteira e profundidade", "🧮 Impureza (Gini × Entropia)", "📈 Árvore de regressão"])
    with t1:
        a, b, c, d = st.columns(4)
        nome = a.selectbox("Dados", ml.DATASETS_2D, index=0, key="t111d")
        prof = b.slider("max_depth", 1, 15, 3, key="t111p", help="Máximo de perguntas em sequência.")
        leaf = c.slider("min_samples_leaf", 1, 40, 1, key="t111l", help="Mínimo de exemplos em cada folha. Valores altos seguram a árvore.")
        crit = d.selectbox("criterion", ["gini", "entropy"], key="t111c", help="Como medir a impureza de um nó.")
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
        p = st.slider("Proporção da classe 1 no nó", 0.0, 1.0, 0.5, 0.01, key="t112p", help="0 = todos da classe 0 (nó puro). 0,5 = metade de cada.")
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
        prof = a.slider("max_depth", 1, 12, 3, key="t113p", help="Máximo de perguntas em sequência.")
        leaf = b.slider("min_samples_leaf", 1, 20, 1, key="t113l", help="Mínimo de exemplos em cada folha.")
        ruido = c.slider("Ruído", 0.05, 0.6, 0.2, 0.05, key="t113r", help="O quanto os pontos se afastam da onda verdadeira.")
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
    lab_objetivo='Três abas. *Dados* é o formato dos pontos: *Luas* (duas meias-luas entrelaçadas), *Círculos* (uma classe dentro de um anel da outra), *Blocos* (dois montes), *Linear* (separáveis por uma reta) e *XOR* (as classes se alternam nos quatro cantos).\n\n- **Aba 1:** *max_depth* (máximo de perguntas em sequência), *min_samples_leaf* (mínimo de exemplos por folha) e *criterion* (como medir a impureza). O mapa colorido mostra onde a árvore diz cada classe. Abra “Ver as regras da árvore” para ler as perguntas.\n- **Aba 2:** compara as duas medidas de impureza.\n- **Aba 3:** uma árvore de regressão tentando seguir uma onda.',
    lab_observe='- **Aba 1:** as fronteiras são sempre retângulos (paralelas aos eixos). Com profundidade alta e folhas pequenas, o treino vai a ~100% e o teste cai (overfitting). Veja a “Diferença treino–teste” crescer.\n- **Aba 2:** as duas curvas valem 0 nos extremos (nó puro) e são máximas em 50%. Os dois critérios são muito parecidos.\n- **Aba 3:** a previsão é uma escada. Com profundidade alta e folhas de 1 exemplo, a árvore persegue o ruído.',
    quiz=[
        Q("Um nó com Gini = 0 é…", ["Totalmente misto", "Puro (só uma classe)", "A raiz", "Inválido"], 1, "Impureza zero significa que todos os exemplos do nó são da mesma classe."),
        Q("O que acontece com uma árvore sem limite de profundidade?",
          ["Faz underfitting", "Tende a decorar o treino (overfitting)", "Fica mais fácil de interpretar", "Não funciona"], 1, "Ela cresce até isolar quase cada exemplo."),
        Q("As fronteiras de decisão de uma árvore são…",
          ["Sempre curvas suaves", "Paralelas aos eixos (retângulos)", "Circulares", "Aleatórias"], 1, "Cada divisão usa um valor de corte em uma única coluna."),
        Q("Qual desses modelos pode dispensar a padronização das colunas?", ["KNN", "Regressão Ridge", "Árvore de decisão", "Nenhum"], 2,
          "As divisões comparam uma coluna com um valor de corte. A escala não muda a ordem dos valores."),
        Q("Em uma árvore de regressão, o que cada folha prevê?",
          ["A classe mais comum", "A média dos valores dos exemplos que caíram nela", "Sempre zero", "O maior valor"], 1,
          "Por isso o resultado é uma escada: cada degrau é a média de uma folha."),
    ],
    codigo='''
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text

# Dados reais: exames de câncer de mama (benigno ou maligno)
d = load_breast_cancer()
X_tr, X_te, y_tr, y_te = train_test_split(d.data, d.target, stratify=d.target, random_state=0)

# Duas árvores: uma sem limites e outra com freios (profundidade 3 e pelo menos 5 exemplos por folha)
livre = DecisionTreeClassifier(random_state=0).fit(X_tr, y_tr)
podada = DecisionTreeClassifier(max_depth=3, min_samples_leaf=5, random_state=0).fit(X_tr, y_tr)
print("sem limite  treino/teste:", livre.score(X_tr, y_tr), round(livre.score(X_te, y_te), 3))   # treino 1.0: decorou
print("max_depth=3 treino/teste:", round(podada.score(X_tr, y_tr), 3), round(podada.score(X_te, y_te), 3))

# Mostra as regras da árvore podada em texto
print(export_text(podada, feature_names=list(d.feature_names)))
''',
)
