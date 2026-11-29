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
</style>
"""


def aplicar():
    st.markdown(CSS, unsafe_allow_html=True)


def chip(texto, tipo=""):
    return f'<span class="chip {tipo}">{texto}</span>'


def kpi(valor, rotulo):
    return f'<div class="kpi"><div class="v">{valor}</div><div class="l">{rotulo}</div></div>'
