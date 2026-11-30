import warnings

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.decomposition import PCA
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from core import audio, ml
from core.lesson import Card, Lesson, Q

CARDS = [
    Card("O desafio",
         "Construir um **reconhecedor de comandos sonoros**: dado um clipe de ~1 segundo, dizer **qual comando** foi emitido. É a versão em miniatura do que fazem os assistentes de voz "
         "para detectar palavras-chave (*keyword spotting*), e é, no fundo, o **projeto final** desta trilha.\n\n"
         "Num projeto clássico (como o conjunto público *Mini Speech Commands*, do Google) são 8 palavras faladas em inglês. Aqui, para o app rodar leve e **sem baixar nada**, os comandos são **sons sintéticos** gerados na hora: "
         "um chiado que sobe, um que desce, dois toques, um tom longo, uma sirene e um ruído filtrado. O pipeline é o mesmo.",
         destaque="Um projeto completo de áudio, do sinal ao modelo."),
    Card("O pipeline",
         "1. **Gerar ou coletar** os clipes (aqui, com variações aleatórias de “voz”, velocidade e ruído, como se fossem falantes diferentes).\n"
         "2. **Pré-processar:** duração fixa e normalização.\n"
         "3. **Extrair características:** MFCC (média e desvio ao longo do tempo) mais estatísticas do espectro (o centroide e sua inclinação, a fração ativa, a variação de energia).\n"
         "4. **Treinar e comparar** modelos clássicos.\n"
         "5. **Avaliar** no teste e **analisar os erros**.\n"
         "6. **Testar a robustez** (com ruído!).",
         tipo="dica"),
    Card("Características que fazem sentido",
         "Um bom engenheiro escolhe as características pensando no problema. O **centroide espectral** é o “centro de massa” do espectro: indica se o som é mais agudo ou mais grave. "
         "“Sobe” e “desce” diferem pela **direção** do tom, então vale incluir a **inclinação** do centroide ao longo do tempo. "
         "“Dois toques” e “tom longo” diferem pela **fração do tempo com som**. Os MFCCs captam o formato geral do espectro.\n\n"
         "Se o modelo confunde duas classes, quase sempre falta uma característica que as distinga.",
         destaque="Os erros do modelo apontam as características que faltam."),
    Card("Treinar com poucos dados",
         "Com algumas dezenas de clipes por classe e um vetor de ~30 números, **modelos clássicos** (Random Forest, SVM, Gradient Boosting) treinam em segundos e funcionam bem. "
         "Uma rede neural (MLP) também serve. Uma **CNN sobre o espectrograma** seria o próximo degrau, com mais dados.", tipo="ideia"),
    Card("A pegadinha: o ruído",
         "Modelos treinados só com áudio **limpo** costumam desmoronar quando aparece ruído de fundo. É uma das limitações mais conhecidas desse tipo de solução. "
         "A defesa mais simples é o **data augmentation**: treinar também com cópias dos clipes com **ruído em vários níveis**. Você vai medir essa diferença no passo ④.",
         tipo="cuidado"),
    Card("Limites desta solução",
         "- **Vocabulário fechado:** só reconhece os comandos que viu. Um som novo será forçado a virar um deles.\n"
         "- **Características feitas à mão** descartam detalhes do tempo. CNNs, RNNs e Transformers aprendem isso sozinhos.\n"
         "- **Dados sintéticos** são mais simples que a fala real (sotaques, ruídos reais, eco).\n"
         "- É um **classificador de clipes**, não um detector contínuo em tempo real.\n\n"
         "Saber nomear essas limitações é parte do trabalho de quem entrega um modelo.", tipo="cuidado"),
]

LABS = list(audio.COMANDOS)
RUIDOS_TESTE = [0.03, 0.1, 0.2, 0.4, 0.8]
MODELOS = ["Random Forest", "SVM", "Gradient Boosting", "Rede neural (MLP)"]


def _modelo(nome):
    if nome == "Random Forest": return RandomForestClassifier(200, random_state=0)
    if nome == "SVM": return make_pipeline(StandardScaler(), SVC(probability=True, random_state=0))
    if nome == "Gradient Boosting": return GradientBoostingClassifier(random_state=0)
    return make_pipeline(StandardScaler(), MLPClassifier((32,), max_iter=800, random_state=0))


@st.cache_data(show_spinner="Gerando e extraindo características dos sons…")
def _gerar(n_por_classe, ruidos, seed):
    r = np.random.default_rng(seed); X, y = [], []
    for c in LABS:
        for _ in range(n_por_classe):
            X.append(audio.caracteristicas(audio.sintetizar(c, r, float(r.choice(list(ruidos)))))); y.append(c)
    return np.array(X), np.array(y)


@st.cache_resource(show_spinner="Treinando o modelo…")
def _treinar(nome, aug, n):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        X, y = _gerar(n, (0.03, 0.1, 0.2, 0.4) if aug else (0.03,), 0)
        return _modelo(nome).fit(X, y)


@st.cache_data(show_spinner="Avaliando…")
def _avaliar(nome, aug, n):
    m = _treinar(nome, aug, n); curva = {}; cms = {}
    for r in RUIDOS_TESTE:
        Xt, yt = _gerar(25, (r,), 1000 + int(r * 100)); p = m.predict(Xt); curva[r] = float((p == yt).mean()); cms[r] = confusion_matrix(yt, p, labels=LABS)
    return curva, cms


def lab():
    passo = st.segmented_control("Passo do projeto", ["① Os sons", "② Características", "③ Treinar e comparar", "④ Teste e robustez", "⑤ Teste você mesmo"],
                                 default="① Os sons", key="t216passo") or "① Os sons"
    st.write("")
    if passo == "① Os sons":
        cmd = st.selectbox("Comando", LABS, format_func=lambda c: f"{c} — {audio.COMANDOS[c]}", key="t216cmd")
        cols = st.columns(3)
        for i, col in enumerate(cols):
            x = audio.sintetizar(cmd, np.random.default_rng(10 + i), 0.03)
            with col:
                st.audio(audio.wav_bytes(x), format="audio/wav")
                f, t, S = audio.espectrograma(x); fig, ax = ml.fig(3.6, 2.6); ax.pcolormesh(t, f, S, cmap="magma", shading="auto", vmin=S.max() - 70); ax.set_title(f"variação {i + 1}", fontsize=9); ax.grid(False)
                ml.mostrar(fig)
        st.caption("Cada clipe do mesmo comando é um pouco diferente (‘voz’ mais aguda ou grave, mais rápido ou lento) — é a variação entre falantes que o modelo precisa tolerar.")
    elif passo == "② Características":
        X, y = _gerar(60, (0.03,), 0)
        nomes = [f"mfcc{i}_média" for i in range(13)] + [f"mfcc{i}_desvio" for i in range(13)] + ["centroide_médio", "centroide_desvio", "centroide_inclinação", "fração_ativa", "variação_energia"]
        st.markdown(f"Cada clipe virou um vetor de **{X.shape[1]} números**. Exemplo (primeiras colunas):")
        st.dataframe(pd.DataFrame(X[::60][:, :6], columns=nomes[:6], index=LABS).round(2), width="stretch")
        Z = PCA(2).fit_transform(StandardScaler().fit_transform(X))
        fig, (ax1, ax2) = ml.plt.subplots(1, 2, figsize=(11, 4))
        for i, c in enumerate(LABS): ax1.scatter(*Z[y == c].T, s=18, color=ml.CLASSES[i % 4] if i < 4 else ["#6b7570", "#7c3aed"][i - 4], label=c, edgecolor="white", linewidth=.3)
        ax1.legend(fontsize=7, ncol=2); ax1.set_title("360 clipes projetados em 2D (PCA)"); ax1.set_xlabel("PC1"); ax1.set_ylabel("PC2"); ax1.grid(False)
        i_inc = nomes.index("centroide_inclinação")
        for i, c in enumerate(LABS): ax2.hist(X[y == c, i_inc], bins=20, alpha=.6, label=c, color=ml.CLASSES[i % 4] if i < 4 else ["#6b7570", "#7c3aed"][i - 4])
        ax2.set_title("A feature ‘inclinação do centroide’ separa sobe × desce"); ax2.set_xlabel("inclinação (Hz por quadro)"); ax2.legend(fontsize=7)
        ml.mostrar(fig)
        st.caption("Os grupos já aparecem separados mesmo em 2 dimensões. À direita, uma feature **pensada para o problema**: positiva em ‘sobe’, negativa em ‘desce’, ~zero nos demais.")
    elif passo == "③ Treinar e comparar":
        a, b = st.columns(2)
        n = a.slider("Clipes por comando (treino)", 10, 120, 60, 10, key="t216n", help="Quantos clipes de cada comando entram no treino."); aug = b.checkbox("Treinar com ruído (augmentation)", key="t216aug", help="Treina também com cópias dos clipes com ruído em vários níveis.")
        X, y = _gerar(n, (0.03, 0.1, 0.2, 0.4) if aug else (0.03,), 0)
        cv = StratifiedKFold(5, shuffle=True, random_state=0); res = {}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for nm in MODELOS: res[nm] = cross_val_score(_modelo(nm), X, y, cv=cv)
        fig, ax = ml.fig(8, 3.2); ax.boxplot([res[m] for m in MODELOS], vert=False, patch_artist=True, boxprops=dict(facecolor="#cfe9e5", edgecolor=ml.VERDE), medianprops=dict(color=ml.AMBAR, lw=2.4))
        ax.set_yticklabels(MODELOS); ax.set_xlabel("acurácia (validação cruzada, 5 folds)"); ax.set_xlim(.5, 1.01)
        ml.mostrar(fig)
        st.dataframe(pd.DataFrame({"média": {m: res[m].mean() for m in MODELOS}, "desvio": {m: res[m].std() for m in MODELOS}}).round(3), width="stretch")
        st.caption("Na validação cruzada **do mesmo tipo de áudio** do treino, todos vão muito bem — porque o problema sintético é limpo. O teste que realmente importa vem no próximo passo: **dados diferentes dos de treino**.")
    elif passo == "④ Teste e robustez":
        a, b, c = st.columns(3)
        nm = a.selectbox("Modelo", MODELOS, key="t216nm"); n = b.slider("Clipes por comando (treino)", 10, 120, 60, 10, key="t216n2"); comp = c.checkbox("Comparar com e sem ruído no treino", value=True, key="t216comp")
        curva_l, cms_l = _avaliar(nm, False, n); curva_a, cms_a = _avaliar(nm, True, n)
        fig, (ax1, ax2) = ml.plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [1.1, 1]})
        ax1.plot(RUIDOS_TESTE, [curva_l[r] for r in RUIDOS_TESTE], marker="o", lw=2.6, color=ml.ROSA, label="treinado só com áudio limpo")
        if comp: ax1.plot(RUIDOS_TESTE, [curva_a[r] for r in RUIDOS_TESTE], marker="o", lw=2.6, color=ml.VERDE, label="treinado com ruído (augmentation)")
        ax1.axhline(1 / len(LABS), color=ml.CINZA, ls="--", label="acaso (1/6)"); ax1.set_xlabel("ruído no teste (desvio do ruído branco)"); ax1.set_ylabel("acurácia"); ax1.set_ylim(0, 1.03); ax1.legend(fontsize=8); ax1.set_title("Robustez ao ruído")
        alvo = st.select_slider("Matriz de confusão para o ruído", RUIDOS_TESTE, value=0.2, key="t216ru", help="Escolhe com qual nível de ruído detalhar os erros na matriz.")
        cm = (cms_a if comp else cms_l)[alvo]; ax2.imshow(cm, cmap="BuGn"); ax2.set_xticks(range(6)); ax2.set_yticks(range(6)); ax2.set_xticklabels(LABS, rotation=45, fontsize=8); ax2.set_yticklabels(LABS, fontsize=8)
        for (i, j), v in np.ndenumerate(cm): ax2.text(j, i, int(v), ha="center", va="center", fontsize=8, color="white" if v > cm.max() * .55 else "#1d2b2a")
        ax2.set_title(f"Confusão (ruído {alvo}) — {'com' if comp else 'sem'} augmentation"); ax2.grid(False); ax2.set_xlabel("previsto"); ax2.set_ylabel("real")
        ml.mostrar(fig)
        k = st.columns(3); k[0].metric("Limpo (0,03) — só limpo", f"{curva_l[0.03]:.0%}"); k[1].metric("Ruído 0,2 — só limpo", f"{curva_l[0.2]:.0%}"); k[2].metric("Ruído 0,2 — com augmentation", f"{curva_a[0.2]:.0%}")
        st.info("**Análise de erros:** o modelo treinado só com áudio limpo vai bem no limpo e **desaba** com ruído — com o ruído, o que ele aprendeu a medir (as características do sinal limpo) deixa de existir. "
                "Treinar com ruído em vários níveis restaura boa parte do desempenho, mas há um limite: com ruído muito alto (0,8) até o melhor modelo erra bastante.")
    else:
        a, b, c, d = st.columns(4)
        cmd = a.selectbox("Comando a emitir", LABS, key="t216e"); voz = b.slider("‘Voz’ (grave ↔ aguda)", 0.7, 1.4, 1.0, 0.05, key="t216voz")
        vel = c.slider("Velocidade", 0.7, 1.4, 1.0, 0.05, key="t216vel"); ru = d.slider("Ruído", 0.0, 0.8, 0.05, 0.01, key="t216ru2")
        e, f_ = st.columns(2)
        nm = e.selectbox("Modelo", MODELOS, key="t216nm2"); aug = f_.checkbox("Modelo treinado com ruído", value=True, key="t216aug2")
        x = audio.sintetizar(cmd, np.random.default_rng(int(voz * 100 + vel * 10)), ru, voz, vel)
        st.audio(audio.wav_bytes(x), format="audio/wav")
        m = _treinar(nm, aug, 60); p = m.predict_proba(audio.caracteristicas(x)[None])[0]; classes = list(m.classes_)
        pred = classes[int(np.argmax(p))]
        fig, (ax1, ax2) = ml.plt.subplots(1, 2, figsize=(11, 3.4))
        f, t, S = audio.espectrograma(x); ax1.pcolormesh(t, f, S, cmap="magma", shading="auto", vmin=S.max() - 70); ax1.set_title("Espectrograma do que você montou"); ax1.grid(False)
        ordem = np.argsort(p)[::-1]; ax2.barh([classes[i] for i in ordem][::-1], p[ordem][::-1], color=[ml.VERDE if classes[i] == pred else "#cfc7b2" for i in ordem][::-1]); ax2.set_xlim(0, 1); ax2.set_title("Probabilidades do modelo")
        ml.mostrar(fig)
        (st.success if pred == cmd else st.error)(f"O modelo entendeu: **{pred}** ({p.max():.0%}) — você emitiu **{cmd}**.")
        st.caption("Aumente o ruído e desligue o treino com ruído: o modelo passa a errar e às vezes fica com baixa confiança. Mude a ‘voz’ e a velocidade para além da faixa de treino (0,8–1,25 e ±10%) e veja a generalização falhar.")


LESSON = Lesson(
    id="projeto-comandos", trilha="t2", num=16, parte="Parte 5 · Projeto final",
    titulo="Projeto final: reconhecedor de comandos sonoros",
    ideia="Do sinal bruto ao modelo: gerar, extrair características, treinar, avaliar — e descobrir como o ruído quebra tudo.",
    duracao="30 min", cards=CARDS, lab=lab, lab_titulo="Projeto guiado",
    estados_teste=[{"t216passo": p} for p in ["② Características", "③ Treinar e comparar", "④ Teste e robustez", "⑤ Teste você mesmo"]]
                  + [{"t216passo": "⑤ Teste você mesmo", "t216e": c, "t216nm2": "SVM"} for c in LABS[:2]],
    lab_objetivo='O laboratório é um **projeto guiado em 5 passos**. Percorra na ordem pelos botões no alto: ① Os sons, ② Características, ③ Treinar e comparar, ④ Teste e robustez, ⑤ Teste você mesmo.\n\n- **①:** escolha um comando e ouça três variações dele.\n- **②:** veja o clipe virar um vetor de números (as características).\n- **③:** compare quatro modelos. *Clipes por comando* é o tamanho do treino. *Treinar com ruído* liga o data augmentation.\n- **④:** teste os modelos com ruído crescente. *Matriz de confusão para o ruído* escolhe o nível de ruído a detalhar.\n- **⑤:** monte um som (comando, voz, velocidade, ruído) e veja o que o modelo entende.',
    lab_observe='- **②:** os grupos já aparecem separados mesmo em 2 dimensões. À direita, uma característica **pensada para o problema**: positiva em “sobe”, negativa em “desce”.\n- **③:** na validação cruzada com o mesmo tipo de áudio do treino, todos vão muito bem, porque o problema sintético é limpo. O teste que importa vem no passo ④.\n- **④:** o modelo treinado só com áudio limpo vai bem no limpo e **desaba** com ruído. Treinar com ruído restaura boa parte do desempenho, mas com ruído muito alto até o melhor erra bastante.\n- **⑤:** aumente o ruído e desligue o treino com ruído: o modelo passa a errar. Mude a voz e a velocidade para além da faixa de treino e veja a generalização falhar.',
    quiz=[
        Q("Por que a “inclinação do centroide espectral” ajuda a separar “sobe” de “desce”?", ["Mede o volume", "Mostra a direção de variação do tom ao longo do tempo", "Conta toques", "Remove ruído"], 1,
          "É positiva se o tom sobe e negativa se desce."),
        Q("Um modelo treinado só com áudio limpo, testado com muito ruído, tende a…", ["Melhorar", "Piorar muito", "Ficar igual", "Ignorar o ruído"], 1, "O que ele aprendeu a medir deixa de valer."),
        Q("Qual a defesa mais simples contra essa fragilidade?", ["Reduzir o número de classes", "Data augmentation: treinar também com ruído em vários níveis", "Usar menos características", "Trocar a taxa de amostragem"], 1,
          "O modelo aprende a ignorar o ruído."),
        Q("Qual é uma limitação do reconhecedor deste projeto?", ["Aceita frases ilimitadas", "Só reconhece os comandos do vocabulário de treino", "Funciona em tempo real em qualquer microfone", "Não usa características"], 1, "O vocabulário é fechado."),
        Q("Por que a validação cruzada sobre os mesmos dados limpos dá notas muito altas?", ["Porque o modelo é perfeito", "Porque treino e validação têm a mesma distribuição (limpa), e o teste real é outro", "Porque usa mais dados", "Porque o ruído foi removido do mundo"], 1,
          "Avalie sempre em condições parecidas com as do uso real."),
    ],
    codigo='''
import numpy as np, librosa                                   # instale com: pip install librosa
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

COMANDOS = ["down", "go", "left", "no", "right", "stop", "up", "yes"]   # como no Mini Speech Commands

def features(caminho, sr=16000):
    y, _ = librosa.load(caminho, sr=sr)
    y = librosa.util.fix_length(y, size=sr)                              # 1 segundo
    y = y / (np.abs(y).max() + 1e-9)                                     # normaliza o volume
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)                   # formato do espectro
    cent = librosa.feature.spectral_centroid(y=y, sr=sr)[0]              # "centro de massa" do espectro
    return np.r_[mfcc.mean(1), mfcc.std(1), cent.mean(), cent.std()]     # vetor de números por clipe

# Com os seus arquivos de áudio e rótulos (descomente e rode):
# X = np.array([features(p) for p in caminhos]); y = np.array(rotulos)
# X_tr, X_te, y_tr, y_te = train_test_split(X, y, stratify=y, test_size=0.2, random_state=0)
# m = RandomForestClassifier(300, random_state=0).fit(X_tr, y_tr)
# print(classification_report(y_te, m.predict(X_te)))
# print(confusion_matrix(y_te, m.predict(X_te), labels=COMANDOS))       # análise de erros
# Augmentation simples: some ruído gaussiano (em vários níveis) aos clipes de treino antes de extrair as características.
''',
)
