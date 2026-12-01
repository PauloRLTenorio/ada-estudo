"""Tema visual do app: CSS próprio e pequenos blocos de HTML."""
import streamlit as st

CSS = """
<style>
:root{
  --tinta:#1d2b2a; --papel:#fbf8f2; --papel2:#f1ebdd; --verde:#0f766e; --verde2:#14b8a6;
  --ambar:#b45309; --ambar2:#f59e0b; --rosa:#be185d; --azul:#1d4ed8; --linha:#e3dac6;
}
.block-container{padding-top:2.2rem; max-width:1080px;}
h1,h2,h3{font-family:Georgia,'Times New Roman',serif; letter-spacing:-.01em; color:var(--tinta);}
h1{font-weight:700;}
[data-testid="stSidebar"]{background:var(--papel2); border-right:1px solid var(--linha);}
[data-testid="stSidebarNav"] a{border-radius:10px;}
/* progresso e login ficam no topo da barra lateral, acima da lista de paradas (que pode ficar longa) */
[data-testid="stSidebarContent"]{display:flex; flex-direction:column;}
[data-testid="stSidebarHeader"]{order:-3;}
[data-testid="stSidebarUserContent"]{order:-2; padding-bottom:.5rem; margin-bottom:.5rem; border-bottom:1px solid var(--linha);}
[data-testid="stSidebarNav"]{order:0;}

/* cabeçalho de parada */
.parada-topo{display:flex; gap:.6rem; align-items:center; flex-wrap:wrap; margin-bottom:.2rem;}
.chip{display:inline-block; padding:.18rem .65rem; border-radius:999px; font-size:.78rem; font-weight:600;
      background:#e2f3f0; color:var(--verde); border:1px solid #b8e0da;}
.chip.ambar{background:#fdf0d9; color:var(--ambar); border-color:#f3d9a8;}
.chip.cinza{background:#eee9dc; color:#5b6460; border-color:var(--linha);}
.ideia{font-family:Georgia,serif; font-size:1.18rem; line-height:1.5; color:#34504d;
       border-left:4px solid var(--verde2); padding:.2rem 0 .2rem 1rem; margin:.4rem 0 1.1rem 0;}

/* cartão (container com chave cartao_<tipo>) */
[class*="st-key-cartao_"]{background:#fffdf8; border:1px solid var(--linha)!important; border-radius:20px!important;
        padding:1.3rem 1.7rem 1.2rem!important; min-height:250px;
        box-shadow:0 1px 0 #fff inset, 0 10px 28px -18px rgba(29,43,42,.45);}
.st-key-cartao_ideia{border-top:6px solid var(--verde2)!important;}
.st-key-cartao_cuidado{border-top:6px solid var(--ambar2)!important; background:#fffaf0!important;}
.st-key-cartao_dica{border-top:6px solid var(--azul)!important;}
.st-key-cartao_formula{border-top:6px solid var(--rosa)!important;}
.num{font-size:.78rem; letter-spacing:.14em; text-transform:uppercase; color:#7a857f; font-weight:700;}
[class*="st-key-cartao_"] h3{margin:.2rem 0 .6rem 0; font-size:1.55rem;}
[class*="st-key-cartao_"] p, [class*="st-key-cartao_"] li{font-size:1.06rem; line-height:1.62;}
.destaque{background:var(--papel2); border-radius:12px; padding:.7rem 1rem; margin-top:.8rem;
          font-size:1.02rem; color:#2b3a39;}
.pontos{display:flex; gap:.4rem; justify-content:center; margin:.8rem 0 .2rem;}
.pontos span{width:9px; height:9px; border-radius:50%; background:#d9d0ba;}
.pontos span.on{background:var(--verde); width:26px; border-radius:6px;}
.pontos span.feito{background:var(--verde2);}

/* mapa da trilha (home) */
.mapa{position:relative; margin:.4rem 0 1.4rem 0; padding-left:1.6rem; border-left:3px dashed #cdbf9f;}
.parada{position:relative; margin:0 0 .55rem 0; padding:.55rem .9rem; border-radius:14px; background:#fffdf8;
        border:1px solid var(--linha);}
.parada:before{content:""; position:absolute; left:-2.18rem; top:50%; width:15px; height:15px; margin-top:-8px;
        background:#fffdf8; border:3px solid var(--verde); border-radius:50%;}
.parada.ok:before{background:var(--verde);}
.parada b{font-family:Georgia,serif;}
.parada small{color:#6b7570;}

.kpi{background:#fffdf8; border:1px solid var(--linha); border-radius:16px; padding:.8rem 1rem;}
.kpi .v{font-family:Georgia,serif; font-size:1.7rem; font-weight:700; color:var(--verde);}
.kpi .l{font-size:.82rem; color:#6b7570;}

.hero{background:linear-gradient(135deg,#0f766e 0%,#115e59 55%,#134e4a 100%); color:#f2fbf9; border-radius:26px;
      padding:2.2rem 2.2rem 2rem; margin-bottom:1.4rem;}
.hero h1{color:#fff; font-size:2.5rem; margin:.1rem 0 .4rem;}
.hero p{font-size:1.14rem; line-height:1.55; color:#d3efea; max-width:46rem;}
.hero .tag{font-size:.8rem; letter-spacing:.16em; text-transform:uppercase; color:#8ee3d6; font-weight:700;}

.fonte{font-size:.94rem; color:#4b5754;}
.fonte code{background:#efe8d6; border-radius:6px; padding:.05rem .35rem;}
div[data-testid="stMetric"]{background:#fffdf8; border:1px solid var(--linha); border-radius:14px; padding:.55rem .8rem;}
.chip.azul{background:#e3ebfb; color:#1d4ed8; border-color:#bccdf5;}

/* ---- laboratório da parada 1 (mapa dos tipos, tabela de papéis, resultado) ---- */
.grupo-tipo{font-size:.76rem; letter-spacing:.07em; text-transform:uppercase; color:#6b7570; margin:.05rem 0 .4rem; font-weight:700;}
.grupo-tipo span{text-transform:none; letter-spacing:0; font-weight:500;}
.passo-mapa{font-size:.9rem; color:#4b5754; margin:.5rem 0 .25rem;}
.voce-esta{font-size:.93rem; color:#4b5754; margin:.5rem 0 .8rem;}
.pergunta{background:#fff8e6; border:1px solid #f3d9a8; border-left:6px solid var(--ambar2); border-radius:12px;
          padding:.7rem 1rem; margin:.2rem 0 .8rem; font-size:1.1rem; line-height:1.45; color:#3b2f0f;}
.pergunta small{display:block; color:#7a6a3a; margin-top:.2rem; font-size:.87rem;}
.tab-ml{width:100%; border-collapse:separate; border-spacing:0; font-size:.88rem; background:#fffdf8;
        border:1px solid var(--linha); border-radius:12px; overflow:hidden; margin:.2rem 0 .3rem;}
.tab-ml th,.tab-ml td{padding:.24rem .4rem; text-align:center; border-bottom:1px solid var(--linha); vertical-align:middle;}
.tab-ml tr:last-child td{border-bottom:none;}
.tab-ml th{font-weight:700; line-height:1.2; padding-top:.45rem; padding-bottom:.4rem;}
.tab-ml th small{display:block; font-weight:500; color:#6b7570; font-size:.76rem;}
.tab-ml th .chip{display:inline-block; margin-top:.25rem; font-size:.66rem; padding:.03rem .45rem;}
.tab-ml .c-alvo{background:#e2f3f0; color:#0b5a53; font-weight:700;}
.tab-ml .c-off,.tab-ml .c-nao{background:#f4efe2; color:#9aa39e;}
.tab-ml .c-nao{font-style:italic;}
.tab-ml .c-rec{background:#fdf0d9; color:#8a4a07; font-weight:700;}
.tab-ml .ok{color:#0f766e; font-weight:700;} .tab-ml .nao-ok{color:#b45309; font-weight:700;}
.dot{display:inline-block; min-width:1.5rem; height:1.5rem; line-height:1.5rem; border-radius:50%; color:#fff; font-weight:700; font-size:.82rem;}
.legenda-tab{font-size:.84rem; color:#6b7570; margin:.1rem 0 .9rem;}
.res{background:#fffdf8; border:1px solid var(--linha); border-left:6px solid var(--verde2); border-radius:14px;
     padding:.7rem 1rem .75rem; margin:.5rem 0 .6rem;}
.res.alerta{border-left-color:var(--ambar2);}
.res-t{font-size:.74rem; text-transform:uppercase; letter-spacing:.1em; color:#7a857f; font-weight:700;}
.res-v{font-family:Georgia,'Times New Roman',serif; font-size:2.05rem; font-weight:700; color:var(--tinta); line-height:1.15;}
.res-s{font-size:.95rem; color:#4b5754; margin-top:.1rem;}
.barra-prob{display:flex; height:11px; border-radius:8px; overflow:hidden; margin-top:.55rem; background:#eee9dc;}
.barra-prob i{display:block; height:100%;}
.passos{margin:.2rem 0 .8rem; padding-left:1.2rem; font-size:.97rem; line-height:1.55;}
.passos li{margin-bottom:.2rem;}
.nota-grupo{font-size:.86rem; color:#6b7570;}
@media (max-width: 640px){.res-v{font-size:1.6rem;} .pergunta{font-size:1.02rem;}}
.st-key-t101_graf img{max-width:700px; display:block; margin:0 auto;}
.banner-dev{position:fixed; top:.5rem; left:50%; transform:translateX(-50%); z-index:999991; background:#fde68a; color:#78350f;
            border:1px solid #f59e0b; border-radius:999px; padding:.12rem .85rem; font-size:.78rem; font-weight:700;
            box-shadow:0 2px 8px rgba(0,0,0,.12); pointer-events:none;}
</style>
"""


def aplicar():
    st.markdown(CSS, unsafe_allow_html=True)


def chip(texto, tipo=""):
    return f'<span class="chip {tipo}">{texto}</span>'


def kpi(valor, rotulo):
    return f'<div class="kpi"><div class="v">{valor}</div><div class="l">{rotulo}</div></div>'
