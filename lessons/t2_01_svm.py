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
         "Imagine duas classes de pontos bem separadas. Existem **infinitas retas** que as dividem. Qual escolher?\n\n"
         "O **SVM** (*Support Vector Machine*, ou máquina de vetores de suporte) responde: a que deixa **a maior folga** entre ela e os pontos mais próximos de cada classe. "
         "Essa folga é a **margem**, e uma margem grande tende a generalizar melhor.",
         destaque="SVM escolhe a reta com a maior folga dos dois lados."),
    Card("Margem e vetores de suporte",
         "Em duas colunas, a fronteira é uma **reta**. Em três, um **plano**. Em muitas, chama-se **hiperplano** (a mesma ideia, em mais dimensões). "
         "Matematicamente, ele é $w\\cdot x+b=0$, e a margem tem largura $\\frac{2}{\\lVert w\\rVert}$. "
         "Maximizar a margem é o mesmo que **minimizar $\\lVert w\\rVert$**, com cada ponto do lado certo.\n\n"
         "O mais curioso: só os pontos **encostados na margem** decidem a solução. Eles são os **vetores de suporte**. "
         "Se você remover qualquer outro ponto, a fronteira não muda.", tipo="formula",
         destaque="Poucos pontos (os vetores de suporte) definem toda a fronteira."),
    Card("Margem suave e o parâmetro C",
         "Dados reais se misturam, e exigir uma separação perfeita (margem rígida) é frágil. A **margem suave** tolera alguns pontos dentro da margem ou do lado errado, pagando uma **penalidade**.\n\n"
         "O hiperparâmetro **C** regula essa troca:\n\n"
         "- **C alto:** penaliza muito os erros. A margem fica estreita e o modelo ajusta bem o treino (risco de **overfitting**).\n"
         "- **C baixo:** tolera erros. A margem fica larga e a fronteira mais simples (risco de **underfitting**).", tipo="dica"),
    Card("Quando a reta não basta",
         "Imagine pontos em **uma única linha**: a classe A fica no meio e a classe B nas duas pontas. **Nenhum ponto de corte** separa as classes.\n\n"
         "Mas se criamos uma segunda coordenada, $x^2$ (o quadrado de cada valor), os pontos passam a formar uma parábola e **uma reta** os separa. "
         "A ideia geral: **levar os dados a um espaço com mais dimensões**, onde o problema vira linear.", tipo="ideia"),
    Card("O truque do kernel",
         "Calcular as novas coordenadas pode custar caro (ou ser impossível). O **truque do kernel** contorna isso: o SVM só precisa saber o quanto os pares de pontos são “parecidos” "
         "(o *produto interno*), e o **kernel** calcula isso **como se** os pontos estivessem no espaço grande, sem nunca construí-lo.\n\n"
         "Kernels comuns: **linear** (reta), **polinomial** e **RBF** (gaussiano). O RBF é o padrão e funciona bem na maioria dos casos.", tipo="formula"),
    Card("gamma: o alcance do RBF",
         "No kernel RBF, o **gamma** define o quão longe vai a influência de cada ponto:\n\n"
         "- **gamma alto:** influência curta. A fronteira fica recortada, colada nos pontos (overfitting).\n"
         "- **gamma baixo:** influência longa. A fronteira fica suave (underfitting, parecida com uma reta).\n\n"
         "C e gamma andam juntos. Ajuste os dois com uma busca em grade (valores em potências de 10) e validação cruzada (parada 13 da Trilha 1).", tipo="dica"),
    Card("Na prática, e o SVR",
         "- **Padronize** as colunas: o SVM usa distâncias, e a escala domina o resultado.\n"
         "- Treina bem com dados pequenos ou médios. Fica lento com centenas de milhares de linhas.\n"
         "- Para mais de duas classes, combina vários classificadores de duas classes.\n"
         "- O **SVR** faz **regressão**: ajusta uma curva com um **tubo de largura ε** (epsilon) em volta. Erros **dentro do tubo não são punidos**, e só os pontos fora dele viram vetores de suporte.",
         tipo="ideia"),
]


def lab():
    t1, t2, t3 = st.tabs(["🧲 Margem, C e gamma", "🪄 O truque do kernel (1D → 2D)", "〰️ SVR e o tubo ε"])
    with t1:
        a, b, c, d = st.columns(4)
        ds = a.selectbox("Dados", ["Blocos", "Luas", "Círculos", "Linear", "XOR"], index=1, key="t201d")
        ker = b.selectbox("Kernel", ["rbf", "linear", "poly"], key="t201k", help="linear: reta. rbf: curva suave e flexível. poly: curva polinomial.")
        C = c.select_slider("C", [0.01, 0.1, 1, 10, 100, 1000], value=1, key="t201c", help="Alto: pune muito os erros (margem estreita). Baixo: tolera erros (margem larga).")
        g = d.select_slider("gamma", [0.01, 0.1, 0.5, 1, 5, 20, 100], value=1, key="t201g", disabled=ker == "linear", help="Alcance de cada ponto. Alto: fronteira recortada. Baixo: suave.")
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
        mostrar = st.toggle("Levar para 2D com a nova coordenada x²", key="t201tog", help="Ligado: cada ponto ganha uma segunda coordenada, o quadrado do seu valor.")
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
        eps = a.slider("ε (largura do tubo)", 0.0, 0.8, 0.2, 0.05, key="t201e", help="Erros dentro deste tubo não são punidos.")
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
    lab_objetivo='Três abas.\n\n- **Aba 1:** *Dados* é o formato dos pontos: *Blocos* (dois montes), *Luas* (duas meias-luas), *Círculos* (uma classe dentro de um anel), *Linear* (separáveis por reta) e *XOR* (as classes se alternam nos quatro cantos). *Kernel* define o “tipo” de fronteira (*linear*: reta; *rbf*: curva suave; *poly*: curva polinomial). *C* é a tolerância a erros e *gamma* o alcance de cada ponto (no RBF).\n- **Aba 2:** mostra o truque do kernel em uma linha: ligue o botão para levar os pontos de 1D para 2D.\n- **Aba 3 (SVR):** regressão com SVM. *ε* é a largura do tubo; *C* e *gamma* como na aba 1.',
    lab_observe='- **Aba 1:** a linha cheia é a fronteira; as tracejadas são a margem; os círculos são os **vetores de suporte**. Com *C* pequeno, a margem é larga e há muitos vetores de suporte. Com *gamma* grande, a fronteira desenha “ilhas” em torno dos pontos (overfitting).\n- **Aba 2:** em 1D nenhum ponto de corte separa as classes. Em 2D (com x²), uma reta separa tudo.\n- **Aba 3:** os pontos circulados são os vetores de suporte, os que ficam **fora** do tubo. Aumente ε e eles diminuem.',
    quiz=[
        Q("O que são vetores de suporte?", ["Todos os pontos de treino", "Os pontos encostados na margem (ou dentro/além dela) que definem a fronteira",
                                            "Os outliers removidos", "Os centros dos grupos"], 1, "Só eles influenciam a posição da fronteira."),
        Q("Aumentar muito o C tende a…", ["Alargar a margem e simplificar", "Estreitar a margem e ajustar o treino (risco de overfitting)", "Não ter efeito", "Remover o kernel"], 1,
          "C alto pune os erros fortemente."),
        Q("Qual é o efeito de um gamma muito alto no kernel RBF?",
          ["Fronteira suave, quase uma reta", "Fronteira muito recortada em torno dos pontos (overfitting)", "Margem infinita", "Nenhum"], 1, "A influência de cada ponto fica curtíssima."),
        Q("O “truque do kernel” consiste em…",
          ["Remover colunas", "Calcular a semelhança entre pontos como se estivessem em um espaço maior, sem construí-lo", "Reduzir a dimensão", "Padronizar os dados"], 1,
          "Assim se obtêm fronteiras curvas com um custo viável."),
        Q("No SVR, os pontos dentro do tubo ε…", ["Têm o maior peso", "Não são punidos e não são vetores de suporte", "São removidos do conjunto de dados", "Viram outliers"], 1,
          "O tubo ignora erros pequenos."),
    ],
    codigo='''
from sklearn.datasets import make_moons
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# Dados de exemplo: duas meias-luas (impossíveis de separar com uma reta)
X, y = make_moons(300, noise=0.3, random_state=0)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, stratify=y, random_state=0)

# Pipeline: padroniza e depois o SVM com kernel RBF
pipe = make_pipeline(StandardScaler(), SVC())
# Testa várias combinações de C e gamma (em potências de 10) com validação cruzada
grade = {"svc__kernel": ["rbf"], "svc__C": [0.1, 1, 10, 100], "svc__gamma": [0.01, 0.1, 1, 10]}
busca = GridSearchCV(pipe, grade, cv=5).fit(X_tr, y_tr)

print("melhores:", busca.best_params_, "CV:", round(busca.best_score_, 3), "teste:", round(busca.score(X_te, y_te), 3))
print("vetores de suporte por classe:", busca.best_estimator_[-1].n_support_)
''',
)
