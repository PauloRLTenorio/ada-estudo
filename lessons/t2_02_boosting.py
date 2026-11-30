import numpy as np
import streamlit as st
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor, RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

from core import ml
from core.lesson import Card, Lesson, Q

CARDS = [
    Card("Aprender com os próprios erros",
         "Na floresta (bagging), as árvores são treinadas **em paralelo e independentes**. No **boosting**, elas são treinadas **em sequência**, "
         "e cada árvore nova tenta **corrigir os erros do conjunto até ali**.\n\n"
         "A ideia é combinar muitos modelos **fracos** (só um pouco melhores que o acaso, como árvores bem rasas) em um modelo **forte**.",
         destaque="Bagging reduz variância. Boosting reduz viés."),
    Card("AdaBoost",
         "O nome vem de *Adaptive Boosting*. A cada rodada:\n\n"
         "1. Treina um modelo fraco, comumente um **toco** (uma árvore de profundidade 1: uma única pergunta) em dados **ponderados**. "
         "*Peso* é a importância de cada exemplo para o modelo.\n"
         "2. Mede o erro ponderado $\\varepsilon_t$ e calcula o **peso do modelo**: $\\alpha_t=\\tfrac12\\ln\\frac{1-\\varepsilon_t}{\\varepsilon_t}$ (quanto menos erra, mais manda).\n"
         "3. **Aumenta o peso dos exemplos errados** e diminui o dos acertados, para a próxima rodada focar nos difíceis.\n\n"
         "A previsão final é um **voto ponderado** pelos $\\alpha_t$.", tipo="formula"),
    Card("Gradient Boosting",
         "Generaliza a ideia: cada árvore nova é treinada para prever o **resíduo** (o erro, como na parada 3 da Trilha 1) do modelo atual, e é somada com um pequeno passo:\n\n"
         "$$F_{m}(x)=F_{m-1}(x)+\\eta\\cdot h_m(x)$$\n\n"
         "Aqui $\\eta$ é a **taxa de aprendizado** (*learning rate*) e $h_m$ é a árvore nova. Na regressão com erro quadrático, o resíduo é simplesmente $y-F_{m-1}(x)$. "
         "É como o gradiente descendente que você já viu, mas dando passos **no espaço das funções**.", tipo="formula"),
    Card("XGBoost, LightGBM, CatBoost",
         "São versões modernas e otimizadas do gradient boosting. O **XGBoost** acrescenta **regularização**, rapidez (paralelismo), tratamento de valores ausentes e *early stopping* "
         "(parar quando o erro de validação deixa de melhorar). LightGBM e CatBoost trazem ganhos de velocidade e de tratamento de categorias. "
         "Dominam competições com **dados em tabelas**.", tipo="ideia"),
    Card("Os botões que importam",
         "- `n_estimators`: quantas árvores.\n"
         "- `learning_rate`: o quanto cada árvore contribui. **Taxa menor exige mais árvores**, e costuma generalizar melhor.\n"
         "- `max_depth`: profundidade (árvores **rasas**, de 2 a 6, são o normal).\n"
         "- `subsample`: fração de linhas usada por árvore (reduz o overfitting).\n"
         "- **Early stopping:** pare quando o erro de validação deixa de melhorar.",
         tipo="dica"),
    Card("Cuidados",
         "O boosting é sensível a **ruído e outliers** (ele insiste em corrigir exemplos que são só erro de dado) e **pode sobreajustar** com árvores demais ou taxa alta. "
         "Acompanhe sempre a curva de validação. Em compensação, tende a ser mais preciso que a Random Forest quando bem ajustado.",
         tipo="cuidado"),
]


def adaboost_manual(X, y, T):
    """AdaBoost didático (SAMME binário) com tocos. Retorna lista de (toco, alpha) e pesos por rodada."""
    n = len(X); w = np.ones(n) / n; ys = 2 * y - 1
    modelos, pesos = [], [w.copy()]
    for _ in range(T):
        st_ = DecisionTreeClassifier(max_depth=1, random_state=0).fit(X, y, sample_weight=w)
        pred = 2 * st_.predict(X) - 1
        err = np.clip(w[pred != ys].sum(), 1e-10, 1 - 1e-10)
        alpha = .5 * np.log((1 - err) / err)
        w = w * np.exp(-alpha * ys * pred); w /= w.sum()
        modelos.append((st_, alpha)); pesos.append(w.copy())
    return modelos, pesos


def prever_ada(modelos, X, t):
    s = np.zeros(len(X))
    for st_, a in modelos[:t]:
        s += a * (2 * st_.predict(X) - 1)
    return (s > 0).astype(int)


class _Wrap:
    def __init__(self, f): self.f = f
    def predict(self, X): return self.f(X)


def lab():
    t1, t2, t3 = st.tabs(["🎬 AdaBoost rodada a rodada", "📈 Gradient Boosting (regressão)", "⚖️ Taxa × nº de árvores"])
    with t1:
        a, b = st.columns(2)
        ds = a.selectbox("Dados", ["Luas", "Círculos", "XOR", "Blocos"], key="t202d")
        T = b.slider("Rodadas (tocos)", 1, 60, 5, key="t202t", help="Quantos tocos (árvores de uma pergunta) são somados.")
        X, y = ml.dados2d(ds, 240, .3)
        modelos, pesos = adaboost_manual(X, y, 60)
        w = pesos[T - 1] if T >= 1 else pesos[0]
        f, (ax1, ax2) = ml.plt.subplots(1, 2, figsize=(10.5, 4))
        ml.fronteira(ax1, _Wrap(lambda Z: prever_ada(modelos, Z, T)), X, y, pontos=False)
        for k in (0, 1):
            ax1.scatter(X[y == k, 0], X[y == k, 1], s=14 + 2200 * w[y == k], color=ml.CLASSES[k], edgecolor="white", linewidth=.5, alpha=.9)
        acc = (prever_ada(modelos, X, T) == y).mean(); ax1.set_title(f"{T} toco(s) — acurácia no treino {acc:.0%}\n(tamanho do ponto = peso na próxima rodada)")
        acs = [(prever_ada(modelos, X, t) == y).mean() for t in range(1, 61)]
        ax2.plot(range(1, 61), acs, color=ml.VERDE, lw=2.4); ax2.axvline(T, color=ml.AMBAR, lw=2); ax2.set_xlabel("rodadas"); ax2.set_ylabel("acurácia no treino")
        ax2.set_title("Evolução do conjunto")
        ml.mostrar(f)
        st.caption("Um único toco só sabe cortar com uma reta. A cada rodada, os pontos que ele errou **crescem** (peso maior) e o próximo toco os prioriza; "
                   "a soma ponderada desenha fronteiras complexas.")
    with t2:
        a, b, c = st.columns(3)
        n = a.slider("Nº de árvores", 1, 200, 20, key="t202n", help="Quantas árvores formam o conjunto.")
        lr = b.select_slider("learning_rate", [0.01, 0.05, 0.1, 0.3, 1.0], value=0.3, key="t202lr", help="O quanto cada árvore nova contribui. Menor = mais devagar e mais estável.")
        prof = c.slider("max_depth", 1, 5, 2, key="t202p", help="Profundidade de cada árvore. Rasas (2 a 4) são o normal no boosting.")
        r = np.random.default_rng(6)
        x = np.sort(r.uniform(0, 6, 140)); y = np.sin(x) + .3 * np.cos(3 * x) + r.normal(0, .2, 140)
        m = GradientBoostingRegressor(n_estimators=n, learning_rate=lr, max_depth=prof, random_state=0).fit(x[:, None], y)
        xs = np.linspace(0, 6, 400)[:, None]
        f, (ax1, ax2) = ml.plt.subplots(1, 2, figsize=(10.5, 3.8))
        ax1.scatter(x, y, s=16, color=ml.VERDE, edgecolor="white"); ax1.plot(xs[:, 0], m.predict(xs), color=ml.AMBAR, lw=2.6); ax1.set_title(f"Previsão com {n} árvores")
        res = y - m.predict(x[:, None]); ax2.scatter(x, res, s=16, color=ml.ROSA, edgecolor="white"); ax2.axhline(0, color="#1d2b2a")
        ax2.set_title(f"Resíduos que ainda restam (desvio {res.std():.2f})")
        ml.mostrar(f)
        st.caption("Com 1 árvore, o modelo é grosseiro e os resíduos têm estrutura; cada árvore nova “come” parte do resíduo. "
                   "Taxa alta e muitas árvores deixam o resíduo quase só ruído — e podem decorar o ruído.")
    with t3:
        X, y = ml.dados2d("Luas", 700, .55)
        Xt, Xe, yt, ye = train_test_split(X, y, test_size=.4, random_state=0, stratify=y)
        f, ax = ml.fig(7.2, 4)
        for lr, cor in [(0.03, ml.VERDE), (0.1, ml.AZUL), (0.5, ml.AMBAR), (1.0, ml.ROSA)]:
            m = GradientBoostingClassifier(n_estimators=250, learning_rate=lr, max_depth=3, random_state=0).fit(Xt, yt)
            ax.plot(range(1, 251), [1 - a_ for a_ in (accuracy_stage for accuracy_stage in _stage_acc(m, Xe, ye))], color=cor, lw=2, label=f"lr={lr}")
        ax.set_xlabel("número de árvores"); ax.set_ylabel("erro no teste"); ax.legend()
        ml.mostrar(f)
        st.caption("Taxa grande (0,5–1) atinge seu melhor erro em poucas árvores e depois o erro **volta a subir** (começa a decorar o ruído); "
                   "taxa pequena (0,03) avança devagar e fica estável por mais tempo. Uma taxa moderada costuma dar o melhor equilíbrio. "
                   "É o par **learning_rate × n_estimators** do boosting.")


def _stage_acc(m, X, y):
    for p in m.staged_predict(X):
        yield (p == y).mean()


LESSON = Lesson(
    id="boosting", trilha="t2", num=2, parte="Parte 1 · Classificadores poderosos",
    titulo="Boosting: AdaBoost, Gradient Boosting e XGBoost",
    ideia="Modelos simples treinados em fila, cada um corrigindo o erro do anterior.",
    duracao="20 min", cards=CARDS, lab=lab, lab_titulo="Laboratório",
    lab_objetivo='Três abas para ver o boosting funcionando.\n\n- **Aba 1 (AdaBoost):** *Dados* escolhe o formato dos pontos (Luas, Círculos, XOR, Blocos). *Rodadas* é quantos tocos são somados.\n- **Aba 2 (Gradient Boosting):** regressão com uma curva ondulada. *Nº de árvores*, *learning_rate* e *max_depth* controlam o modelo.\n- **Aba 3:** compara taxas de aprendizado diferentes ao longo das árvores (erro no teste).',
    lab_observe='- **Aba 1:** um toco só sabe cortar com uma reta. A cada rodada, os pontos que ele errou **crescem** (peso maior), e o próximo toco os prioriza. A soma ponderada desenha fronteiras complexas.\n- **Aba 2:** com 1 árvore o modelo é grosseiro e os resíduos têm estrutura. Cada árvore nova “come” parte do resíduo. Taxa alta e muitas árvores deixam o resíduo só ruído, e podem até decorá-lo.\n- **Aba 3:** taxa grande chega ao melhor erro cedo e depois o erro **volta a subir**. Taxa pequena avança devagar e fica estável por mais tempo.',
    quiz=[
        Q("Qual a principal diferença entre bagging e boosting?",
          ["Bagging usa redes neurais", "Bagging treina modelos independentes em paralelo; boosting os treina em sequência, corrigindo erros", "Boosting não usa árvores", "Não há diferença"], 1,
          "A dependência em sequência é a marca do boosting."),
        Q("No AdaBoost, o que acontece com o peso de um exemplo classificado errado?", ["Diminui", "Aumenta", "Fica igual", "É removido"], 1, "Assim a próxima rodada foca nos casos difíceis."),
        Q("No Gradient Boosting com erro quadrático, cada nova árvore tenta prever…", ["A classe", "O resíduo do modelo atual", "A média global", "As colunas"], 1, "Resíduo = valor real menos previsão atual."),
        Q("Diminuir o learning_rate normalmente exige…", ["Menos árvores", "Mais árvores", "Nenhuma mudança", "Remover o max_depth"], 1, "Passos menores precisam de mais passos para chegar ao mesmo ponto."),
        Q("Um risco típico do boosting é…", ["Ser sempre pior que uma árvore", "Sobreajustar ruído e outliers se mal controlado", "Não aceitar dados em tabela", "Exigir imagens"], 1,
          "Acompanhe a validação e use early stopping."),
    ],
    codigo='''
from sklearn.datasets import make_moons
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier
from sklearn.model_selection import cross_val_score
from sklearn.tree import DecisionTreeClassifier

# Dados de exemplo: duas meias-luas com ruído
X, y = make_moons(600, noise=0.35, random_state=0)

# AdaBoost com "tocos" (árvores de profundidade 1) e Gradient Boosting com árvores rasas
adaboost = AdaBoostClassifier(DecisionTreeClassifier(max_depth=1), n_estimators=100, learning_rate=0.5, random_state=0)
gb = GradientBoostingClassifier(n_estimators=300, learning_rate=0.05, max_depth=3, subsample=0.8, random_state=0)
for nome, m in [("AdaBoost", adaboost), ("GradientBoosting", gb)]:
    print(nome, cross_val_score(m, X, y, cv=5).mean().round(3))

# XGBoost (instale com: pip install xgboost): mesma ideia, com regularização e muito mais rápido
# from xgboost import XGBClassifier
# XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=3, subsample=0.8, eval_metric="logloss")
''',
)
