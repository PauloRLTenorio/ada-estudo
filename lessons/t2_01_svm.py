import numpy as np
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR

from core import ml
from core.lesson import Card, Lesson, Q

CARDS = [
    Card("Qual é a melhor reta?",
         "Entre duas classes separáveis, existem **infinitas retas** que as dividem. Qual escolher? "
         "O **SVM** (Support Vector Machine, ou máquina de vetores de suporte) responde: a que deixa **a maior folga** entre ela e os pontos mais próximos de cada classe. "
         "Essa folga é a **margem** — e margem grande tende a generalizar melhor."),
    Card("Margem e vetores de suporte",
         "A fronteira é um **hiperplano** $w\\cdot x+b=0$ e a margem tem largura $\\frac{2}{\\lVert w\\rVert}$. "
         "Maximizar a margem equivale a **minimizar $\\lVert w\\rVert$**, respeitando que cada ponto fique do lado certo.\n\n"
         "Só os pontos **encostados na margem** decidem a solução: são os **vetores de suporte**. "
         "Remover qualquer outro ponto não muda nada — por isso o SVM é compacto e robusto.", tipo="formula",
         destaque="Poucos pontos (os vetores de suporte) definem toda a fronteira."),
    Card("Margem suave e o parâmetro C",
         "Dados reais se sobrepõem; exigir separação perfeita (margem rígida) é frágil. A **margem suave** tolera alguns pontos dentro da margem ou do lado errado, pagando uma **penalidade**.\n\n"
         "O hiperparâmetro **C** regula essa troca:\n\n"
         "- **C alto**: penaliza muito os erros → margem estreita, ajusta bem o treino (risco de **overfitting**).\n"
         "- **C baixo**: tolera erros → margem larga, fronteira mais simples (risco de **underfitting**).", tipo="dica"),
    Card("Quando a reta não basta",
         "Imagine pontos numa única dimensão: a classe A no centro e a B nas duas pontas. **Nenhum ponto de corte** separa as classes. "
         "Mas se criarmos uma segunda coordenada $x^2$, os pontos passam a formar uma parábola e **uma reta** os separa. "
         "A ideia: **levar os dados a um espaço de mais dimensões** onde o problema fica linear.", tipo="ideia"),
    Card("O truque do kernel",
         "Calcular as novas coordenadas pode ficar caríssimo (ou infinito). O **truque do kernel** contorna isso: o SVM só precisa do **produto interno** entre pares de pontos, "
         "e o kernel calcula esse produto **como se** os pontos estivessem no espaço grande — sem nunca construí-lo.\n\n"
         "Kernels comuns: **linear**, **polinomial** e **RBF (gaussiano)**. O RBF é o padrão e funciona bem na maioria dos casos.", tipo="formula"),
    Card("gamma: o alcance do RBF",
         "No kernel RBF, **gamma** define o quão longe a influência de um ponto se estende:\n\n"
         "- **gamma alto**: influência curta → fronteira recortada, colada nos pontos (overfitting).\n"
         "- **gamma baixo**: influência longa → fronteira suave (underfitting, parecida com um linear).\n\n"
         "C e gamma andam juntos: ajuste os dois com busca em grade (escala logarítmica) e validação cruzada.", tipo="dica"),
    Card("Na prática, e SVR",
         "- **Padronize** as variáveis: o SVM usa distâncias, e a escala domina o resultado.\n"
         "- Treina bem com poucos/médios dados; fica lento com centenas de milhares de linhas.\n"
         "- Para várias classes, combina classificadores binários (um-contra-um).\n"
         "- **SVR** faz regressão: ajusta uma função com um **tubo de largura ε** em volta; erros **dentro do tubo não são punidos**, e só os pontos fora dele viram vetores de suporte.",
         tipo="ideia"),
]


def lab():
    t1, t2, t3 = st.tabs(["🧲 Margem, C e gamma", "🪄 O truque do kernel (1D → 2D)", "〰️ SVR e o tubo ε"])
    with t1:
        a, b, c, d = st.columns(4)
        ds = a.selectbox("Dados", ["Blocos", "Luas", "Círculos", "Linear", "XOR"], index=1, key="t201d")
        ker = b.selectbox("Kernel", ["rbf", "linear", "poly"], key="t201k")
        C = c.select_slider("C", [0.01, 0.1, 1, 10, 100, 1000], value=1, key="t201c")
        g = d.select_slider("gamma", [0.01, 0.1, 0.5, 1, 5, 20, 100], value=1, key="t201g", disabled=ker == "linear")
        X, y = ml.dados2d(ds, 260, .35)
        Xt, Xe, yt, ye = train_test_split(X, y, test_size=.3, stratify=y, random_state=0)
        m = SVC(C=C, kernel=ker, gamma=g if ker != "linear" else "scale").fit(Xt, yt)
        gx, gy = ml.malha(X, .04)
        D = m.decision_function(np.c_[gx.ravel(), gy.ravel()]).reshape(gx.shape)
        f, ax = ml.fig(6.8, 4.5)
        ax.contourf(gx, gy, D > 0, levels=[-.5, .5, 1.5], colors=[ml.VERDE, ml.AMBAR], alpha=.2)
        ax.contour(gx, gy, D, levels=[-1, 0, 1], colors=["#1d2b2a"], linestyles=["--", "-", "--"], linewidths=[1, 2.4, 1])
        for k in (0, 1):
            ax.scatter(Xt[yt == k, 0], Xt[yt == k, 1], s=24, color=ml.CLASSES[k], edgecolor="white")
        ax.scatter(*m.support_vectors_.T, s=120, facecolors="none", edgecolors="#1d2b2a", linewidths=1.3, label=f"vetores de suporte ({len(m.support_vectors_)})")
        ax.legend(loc="lower right"); ax.grid(False); ax.set_xlim(gx.min(), gx.max()); ax.set_ylim(gy.min(), gy.max())
        ml.mostrar(f)
        k1, k2, k3 = st.columns(3)
        k1.metric("Treino", f"{m.score(Xt, yt):.0%}"); k2.metric("Teste", f"{m.score(Xe, ye):.0%}"); k3.metric("Vetores de suporte", f"{len(m.support_vectors_)} de {len(Xt)}")
        st.caption("Linha cheia = fronteira; tracejadas = margem; círculos = vetores de suporte. **C pequeno** → margem larga e muitos vetores de suporte. "
                   "**gamma grande** → fronteira desenha ilhas em torno dos pontos.")
    with t2:
        rng = np.random.default_rng(1)
        x = np.r_[rng.uniform(-1, 1, 40), rng.uniform(-3, -1.6, 20), rng.uniform(1.6, 3, 20)]
        y = (np.abs(x) > 1.4).astype(int)
        mostrar = st.toggle("Levar para 2D com a nova coordenada x²", key="t201tog")
        f, ax = ml.fig(7, 3.4)
        if not mostrar:
            ax.scatter(x, np.zeros_like(x), c=[ml.CLASSES[i] for i in y], s=60, edgecolor="white"); ax.set_yticks([]); ax.set_xlabel("x")
            ax.set_title("1D: nenhum ponto de corte separa as classes")
        else:
            ax.scatter(x, x ** 2, c=[ml.CLASSES[i] for i in y], s=60, edgecolor="white")
            ax.axhline(1.96, color="#1d2b2a", lw=2.4); ax.set_xlabel("x"); ax.set_ylabel("x²")
            ax.set_title("2D: uma reta (x² = const) separa perfeitamente")
        ml.mostrar(f)
        st.caption("É exatamente o que o kernel faz — só que de forma implícita e para transformações muito mais ricas.")
    with t3:
        a, b, c = st.columns(3)
        eps = a.slider("ε (largura do tubo)", 0.0, 0.8, 0.2, 0.05, key="t201e")
        Cr = b.select_slider("C", [0.1, 1, 10, 100], value=10, key="t201cr")
        gr = c.select_slider("gamma", [0.1, 0.5, 1, 5, 20], value=1, key="t201gr")
        r = np.random.default_rng(3)
        x = np.sort(r.uniform(0, 6, 80)); yy = np.sin(x) + r.normal(0, .2, 80)
        m = make_pipeline(StandardScaler(), SVR(C=Cr, epsilon=eps, gamma=gr)).fit(x[:, None], yy)
        xs = np.linspace(0, 6, 300)[:, None]; p = m.predict(xs)
        f, ax = ml.fig(7, 3.8)
        ax.fill_between(xs[:, 0], p - eps, p + eps, color=ml.AMBAR, alpha=.22, label="tubo ε")
        ax.plot(xs[:, 0], p, color=ml.AMBAR, lw=2.6); ax.scatter(x, yy, s=22, color=ml.VERDE, edgecolor="white", zorder=3)
        sv = m[-1].support_; ax.scatter(x[sv], yy[sv], s=100, facecolors="none", edgecolors="#1d2b2a")
        ax.legend(); ml.mostrar(f)
        st.caption(f"{len(sv)} de {len(x)} pontos são vetores de suporte (circulados): só os que ficam **fora do tubo**. Aumente ε e eles diminuem.")


LESSON = Lesson(
    id="svm", trilha="t2", num=1, parte="Parte 1 · Classificadores poderosos",
    titulo="SVM: máquinas de vetores de suporte",
    ideia="Escolher a fronteira com a maior folga — e, com kernels, dobrar o espaço para curvá-la.",
    duracao="20 min", cards=CARDS, lab=lab, lab_titulo="Laboratório",
    quiz=[
        Q("O que são vetores de suporte?", ["Todos os pontos de treino", "Os pontos encostados na margem (ou dentro/além dela) que definem a fronteira",
                                            "Os outliers removidos", "Os centros dos clusters"], 1, "Só eles influenciam a posição do hiperplano."),
        Q("Aumentar muito o C tende a…", ["Alargar a margem e simplificar", "Estreitar a margem e ajustar o treino (risco de overfitting)", "Não ter efeito", "Remover o kernel"], 1,
          "C alto pune os erros fortemente."),
        Q("Qual é o efeito de um gamma muito alto no kernel RBF?",
          ["Fronteira suave, quase linear", "Fronteira muito recortada em torno dos pontos (overfitting)", "Margem infinita", "Nenhum"], 1, "A influência de cada ponto fica curtíssima."),
        Q("O ‘truque do kernel’ consiste em…",
          ["Remover variáveis", "Calcular produtos internos como se os dados estivessem em um espaço maior, sem construí-lo", "Reduzir a dimensão", "Padronizar os dados"], 1,
          "Assim se obtêm fronteiras não lineares com custo viável."),
        Q("No SVR, pontos dentro do tubo ε…", ["Têm o maior peso", "Não são punidos e não são vetores de suporte", "São removidos do dataset", "Viram outliers"], 1,
          "O tubo ignora erros pequenos."),
    ],
    codigo='''
from sklearn.datasets import make_moons
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

X, y = make_moons(300, noise=0.3, random_state=0)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, stratify=y, random_state=0)

pipe = make_pipeline(StandardScaler(), SVC())
grade = {"svc__kernel": ["rbf"], "svc__C": [0.1, 1, 10, 100], "svc__gamma": [0.01, 0.1, 1, 10]}
busca = GridSearchCV(pipe, grade, cv=5).fit(X_tr, y_tr)

print("melhores:", busca.best_params_, "CV:", round(busca.best_score_, 3), "teste:", round(busca.score(X_te, y_te), 3))
print("vetores de suporte:", busca.best_estimator_[-1].n_support_)
''',
)
