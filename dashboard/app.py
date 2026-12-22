"""Dashboard do trabalho final da IA004: pedido de demissão em desligamentos formais no RS.

Lê só os resultados salvos pelo notebook final (seção 7, pasta resultados/, copiada para
dashboard/dados/). Não retreina nada e não mostra linhas da base: só agregados, métricas e curvas.
A aba Simulador carrega o modelo final serializado (diferencial opcional do enunciado).

Rodar:  streamlit run dashboard/app.py
"""

import json
from pathlib import Path

import __main__
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

DADOS = Path(__file__).parent / "dados"

# Paleta categórica de referência (skill dataviz): as três primeiras posições, validadas juntas
# para daltonismo. Texto em tinta neutra, nunca na cor da série.
AZUL, LARANJA, VERDE = "#257de0", "#f47230", "#00b894"
CINZA, CINZA_CLARO, TEXTO = "#8a8a8a", "#d9d9d9", "#191919"

# O pré-processador do modelo usa esta função (FunctionTransformer, seção 1.3 do notebook).
# O pickle guarda só a referência "__main__.trata_salario"; ela precisa existir aqui, igual.
SALARIO_MINIMO_2025 = 1518.0
SALARIO_MAX = 50 * SALARIO_MINIMO_2025


def trata_salario(X):
    """Erros de digitação viram NaN e o salário vai para escala log (igual ao notebook)."""
    return np.log1p(X.where(X <= SALARIO_MAX))


__main__.trata_salario = trata_salario

st.set_page_config(page_title="Pedido de demissão no RS", layout="wide")


# ------------------------------------------------------------------ dados
@st.cache_data
def csv(nome, **kw):
    return pd.read_csv(DADOS / nome, **kw)


@st.cache_data
def js(nome):
    return json.loads((DADOS / nome).read_text(encoding="utf-8"))


@st.cache_resource
def modelo():
    return joblib.load(DADOS / "modelo_final.joblib")


R = js("resumo.json")


def br(v, casas=3):
    """Número com vírgula decimal."""
    return f"{v:.{casas}f}".replace(".", ",")


def pct(v, casas=1):
    return f"{100 * v:.{casas}f}%".replace(".", ",")


def mil(v):
    return f"{v:,}".replace(",", ".")


def layout(fig, altura=380, **kw):
    # Título no topo do contêiner e legenda logo acima da área do gráfico, sem se sobreporem.
    tem_titulo = "title" in kw
    if tem_titulo:
        kw["title"] = dict(text=kw["title"], x=0.01, y=0.985, yanchor="top", font=dict(size=15))
    fig.update_layout(
        template="simple_white", height=altura + (50 if tem_titulo else 0),
        margin=dict(l=10, r=10, t=95 if tem_titulo else 45, b=10),
        font=dict(size=13, color=TEXTO), separators=",.",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0), **kw)
    # O simple_white traz shapedefaults pensados para retângulos (linha de largura 0, opacidade
    # 0,3): sem isto, as linhas de referência de add_vline ficam invisíveis e só o rótulo aparece.
    fig.layout.template.layout.shapedefaults = dict(opacity=1, line=dict(width=1.5))
    fig.update_xaxes(showgrid=True, gridcolor="#eeeeee")
    return fig


NOMES_ATRIB = {
    "sexo": "Sexo", "raca_cor": "Raça/cor", "deficiencia_bin": "Deficiência",
    "faixa_etaria": "Faixa etária", "faixa_salarial": "Faixa salarial (em salários mínimos)",
    "escolaridade": "Escolaridade", "setor": "Setor (seção CNAE)",
    "categoria": "Tipo de contrato", "tamanho_estab": "Tamanho do estabelecimento",
}
ORDENS = {
    "faixa_etaria": ["até 24", "25 a 39", "40 a 59", "60 ou mais"],
    "faixa_salarial": ["sem salário", "até 1 SM", "1 a 1,5 SM", "1,5 a 2 SM", "2 a 3 SM",
                       "3 a 5 SM", "mais de 5 SM"],
    "escolaridade": [
        "Analfabeto", "Até 5ª Incompleto", "5ª Completo Fundamental", "6ª a 9ª Fundamental",
        "Fundamental Completo", "Médio Incompleto", "Médio Completo", "Superior Incompleto",
        "Superior Completo", "Pós-Graduação completa", "Mestrado", "Doutorado"],
    "tamanho_estab": ["Zero", "De 1 a 4", "De 5 a 9", "De 10 a 19", "De 20 a 49", "De 50 a 99",
                      "De 100 a 249", "De 250 a 499", "De 500 a 999", "1000 ou Mais"],
}


def curto(texto, n=48):
    """Rótulo longo (tipo de contrato, setor) encurtado no eixo; o nome inteiro fica no hover."""
    return texto if len(texto) <= n else texto[: n - 1] + "…"

st.title("Quem pede demissão? Desligamentos formais no RS")
st.caption(
    f"IA004 · Aprendizado de Máquina Supervisionado (UFRGS) · Lucas Cardoso Azevedo e André "
    f"Bergmann Lisboa · Novo CAGED, setembro de 2025 · resultados do notebook final "
    f"(scikit-learn {R['sklearn']})")

abas = st.tabs(["1. Problema", "2. Dados", "3. Pipeline", "4. Comparação", "5. Otimização",
                "6. Teste", "7. Equidade", "8. Conclusão", "Vídeo", "Model card",
                "Simulador"])

# ------------------------------------------------------------------ 1. Problema
with abas[0]:
    st.subheader("Quando um vínculo com carteira assinada termina, foi o trabalhador que pediu?")
    c = st.columns(4)
    c[0].metric("Desligamentos no RS (set./2025)", mil(R["n_populacao"]))
    c[1].metric("Amostra estratificada", mil(R["n_amostra"]))
    c[2].metric("Foram a pedido", pct(R["taxa_a_pedido"]))
    c[3].metric("Treino / teste", f"{mil(R['n_treino'])} / {mil(R['n_teste'])}")

    etapas = pd.DataFrame({
        "etapa": ["Movimentações no RS", "Só desligamentos",
                  "Sem morte, aposentadoria, culpa recíproca e tipo ignorado",
                  "Amostra aleatória estratificada (semente 42)"],
        "linhas": [254_570, 125_340, R["n_populacao"], R["n_amostra"]]})
    fig = go.Figure(go.Bar(x=etapas.linhas, y=etapas.etapa, orientation="h", marker_color=AZUL,
                           text=[mil(v) for v in etapas.linhas], textposition="outside",
                           hovertemplate="%{y}: %{x:,}<extra></extra>"))
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(range=[0, 300_000], title="linhas")
    st.plotly_chart(layout(fig, 280, title="Do microdado à amostra"), width="stretch")
    st.markdown(
        "- **Fonte:** microdados públicos e não identificados do Novo CAGED (Ministério do "
        "Trabalho e Emprego).\n"
        "- **Target:** `pediu_demissao = 1` para \"desligamento a pedido\"; 0 para demissão sem "
        "ou com justa causa, término de contrato e acordo.\n"
        "- **Uso pretendido:** estudo agregado da rotatividade voluntária, nunca decisões "
        "sobre pessoas.")

# ------------------------------------------------------------------ 2. Dados
with abas[1]:
    st.subheader("Exploração (só no treino)")
    eda = csv("eda_taxas_treino.csv")
    taxa_geral = R["taxa_a_pedido"]
    # Gráfico à esquerda e seletor à direita: com 9 atributos, pills numa coluna estreita
    # quebram em várias linhas e ocupam menos espaço que um selectbox na largura inteira.
    col_graf, col_sel = st.columns([4, 1])
    atrib = col_sel.pills("Atributo", list(NOMES_ATRIB), format_func=NOMES_ATRIB.get,
                          default="faixa_salarial", required=True, wrap=True)
    d = eda[eda.atributo == atrib].copy()
    if atrib in ORDENS:
        ordem = [c for c in ORDENS[atrib] if c in set(d.categoria)]
        d = d.set_index("categoria").loc[ordem].reset_index()
    else:
        d = d.sort_values("taxa")
    pequeno = d.n < 50
    fig = go.Figure(go.Bar(
        x=d.taxa, y=[curto(c) for c in d.categoria], orientation="h",
        marker_color=np.where(pequeno, CINZA_CLARO, AZUL),
        customdata=np.stack([d.n, d.categoria], axis=1),
        hovertemplate="%{customdata[1]}<br>%{x:.1%} a pedido<br>n = %{customdata[0]}<extra></extra>"))
    fig.add_vline(taxa_geral, line_dash="dash", line_color=CINZA,
                  annotation_text=f"geral {pct(taxa_geral)}", annotation_position="top")
    fig.update_xaxes(tickformat=".0%", title="% a pedido", range=[0, max(0.8, d.taxa.max() + 0.05)])
    if atrib in ORDENS:
        fig.update_yaxes(autorange="reversed")
    col_graf.plotly_chart(layout(fig, max(300, 32 * len(d) + 80)), width="stretch")
    st.caption("Barras claras: menos de 50 linhas no treino (estimativa instável).")
    st.markdown(
        "- **Faltantes disfarçados:** salário zero, raça \"Não informada\" e jornada parcial "
        "\"Não Identificado\" (cerca de 2,7% das linhas).\n"
        "- **Sinal fraco e espalhado:** nenhum atributo, sozinho, separa bem as classes.\n"
        "- **Alerta:** indígenas têm só ~12% de pedidos e se concentram num setor e num município, "
        "o que sugere a demissão em massa de um único empregador.\n"
        "- **O que falta:** o tempo de casa, provavelmente o melhor preditor, não está no CAGED.")

# ------------------------------------------------------------------ 3. Pipeline
with abas[2]:
    st.subheader("Tudo dentro de um Pipeline: nada aprende com o fold de validação")
    st.graphviz_chart("""
digraph {
  rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#eef4fc", color="#257de0",
  fontname="Helvetica", fontsize=11]; edge [color="#8a8a8a"];
  X [label="X_train original\\n(16.000 linhas)", fillcolor="#f2f2f2", color="#8a8a8a"];
  P [label="Pré-processamento\\nsalário: limpa + log + mediana\\nescolaridade ordinal\\none-hot (raras < 50)"];
  S [label="Seleção de atributos\\nsem seleção | MI k | L1"];
  M [label="Modelo\\n8 algoritmos + votação soft"];
  L [label="Limiar\\nTunedThresholdClassifierCV"];
  X -> P -> S -> M -> L;
}""")
    col1, col2 = st.columns(2)
    sel = csv("selecao_cv.csv")
    fig = go.Figure(go.Scatter(
        x=sel.auc_media, y=sel.selecao, mode="markers", marker=dict(color=AZUL, size=10),
        error_x=dict(type="data", array=sel.auc_dp, color=AZUL, thickness=1.5),
        hovertemplate="%{y}: %{x:.3f}<extra></extra>"))
    base = sel.loc[sel.selecao == "sem seleção", "auc_media"].iloc[0]
    fig.add_vline(base, line_dash="dash", line_color=CINZA, annotation_text="sem seleção")
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(title="AUC-ROC na CV (logística, 10 folds)")
    col1.plotly_chart(layout(fig, 400, title="Seleção dentro da CV: nenhuma supera o modelo sem seleção"),
                      width="stretch")
    est = csv("estabilidade_selecao.csv")
    est = est.sort_values("MI: folds (de 10)")
    fig = go.Figure([
        go.Bar(x=est["MI: folds (de 10)"], y=est.atributo, orientation="h", name="MI",
               marker_color=AZUL),
        go.Bar(x=est["L1: folds (de 10)"], y=est.atributo, orientation="h", name="L1",
               marker_color=LARANJA)])
    fig.update_xaxes(title="folds em que o atributo foi mantido (de 10)", range=[0, 10.5])
    col2.plotly_chart(layout(fig, 400, barmode="group", bargap=0.25,
                             title="Estabilidade: deficiência e jornada parcial quase nunca entram"),
                      width="stretch")

# ------------------------------------------------------------------ 4. Comparação
with abas[3]:
    st.subheader("Oito algoritmos e uma votação soft, nos mesmos 10 folds")
    sc = csv("scores_cv_secao4.csv")
    sc = sc[sc.modelo != "Dummy (referência)"]
    ordem = sc.groupby("modelo").test_roc_auc.mean().sort_values(ascending=False).index
    fig = go.Figure()
    for m in ordem:
        v = sc.loc[sc.modelo == m, "test_roc_auc"]
        fig.add_trace(go.Box(x=v, name=m, orientation="h", marker_color=AZUL, boxpoints="all",
                             jitter=0.3, line_width=1.2, fillcolor="rgba(37,125,224,0.15)",
                             hovertemplate="%{x:.3f}<extra>" + m + "</extra>"))
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(title="AUC-ROC na validação (um ponto por fold; Dummy = 0,5)")
    st.plotly_chart(layout(fig, 430, showlegend=False), width="stretch")

    c1, c2 = st.columns([1, 1.4])
    c1.metric("Friedman (9 modelos)", f"χ² = {br(R['friedman_chi2'], 1)}")
    c1.caption(f"p = {R['friedman_p']:.1e}".replace(".", ","))
    rk = csv("ranking_medio.csv")
    fig = go.Figure(go.Bar(x=rk.ranking_medio, y=rk.modelo, orientation="h", marker_color=AZUL,
                           text=[br(v, 1) for v in rk.ranking_medio], textposition="outside"))
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(title="ranking médio nos folds (1 = melhor)", range=[0, 9.5])
    c1.plotly_chart(layout(fig, 340), width="stretch")
    pares = csv("testes_pareados.csv").set_index("Par").T.astype(str)
    c2.markdown("**Testes pareados (mesmos folds)**")
    c2.dataframe(pares, width="stretch")
    c2.markdown(
        "- O Friedman indica diferença global, mas foi pensado para vários datasets; aqui ele "
        "descreve o ranking.\n"
        "- **Votação × gradient boosting:** diferença menor que a variação entre folds; nem o "
        "Wilcoxon nem o t corrigido de Nadeau e Bengio distinguem os dois.\n"
        "- **Decisão:** gradient boosting, com o mesmo desempenho e metade do custo.")

# ------------------------------------------------------------------ 5. Otimização
with abas[4]:
    st.subheader("Busca sobre o pipeline inteiro, avaliada por nested CV")
    ne = csv("nested_cv.csv")
    c = st.columns(3)
    c[0].metric("AUC-ROC esperada (nested CV)",
                f"{br(ne.auc_roc.mean())} ± {br(ne.auc_roc.std())}")
    c[1].metric("AUC-PR esperada", f"{br(ne.auc_pr.mean())} ± {br(ne.auc_pr.std())}")
    c[2].metric("Limiar escolhido", br(R["limiar"], 2))
    c[2].caption("pela acurácia balanceada, só no treino")
    st.markdown(f"**Modelo final:** {R['configuracao']}")
    col1, col2 = st.columns(2)
    bt = csv("busca_top.csv")
    fig = go.Figure(go.Scatter(
        x=bt.auc_media, y=[f"#{i + 1}" for i in range(len(bt))], mode="markers",
        marker=dict(color=AZUL, size=10), error_x=dict(array=bt.auc_dp, color=AZUL),
        customdata=bt.configuracao, hovertemplate="%{customdata}<br>%{x:.4f}<extra></extra>"))
    fig.update_yaxes(autorange="reversed", title="posição na busca")
    fig.update_xaxes(title="AUC-ROC na CV interna")
    col1.plotly_chart(layout(fig, 360, title="As 8 melhores configurações quase empatam"),
                      width="stretch")
    le = csv("limiar_estrategias.csv")
    nomes_m = {"bal_acc": "Acur. balanceada", "recall": "Recall", "precision": "Precisão"}
    g = le.groupby("estrategia")[list(nomes_m)].agg(["mean", "std"])
    fig = go.Figure()
    for (est_nome, cor) in zip(g.index, [CINZA, LARANJA, AZUL]):
        fig.add_trace(go.Bar(
            x=list(nomes_m.values()), y=[g.loc[est_nome, (m, "mean")] for m in nomes_m],
            error_y=dict(array=[g.loc[est_nome, (m, "std")] for m in nomes_m]),
            name=est_nome, marker_color=cor, hovertemplate="%{y:.3f}<extra></extra>"))
    fig.update_yaxes(range=[0, 0.8], title="média nos 10 folds (± dp)")
    col2.plotly_chart(layout(fig, 360, barmode="group",
                             title="O limiar muda o comportamento; a AUC não muda"),
                      width="stretch")

# ------------------------------------------------------------------ 6. Teste
with abas[5]:
    st.subheader(f"Teste: {mil(R['n_teste'])} desligamentos, usados uma única vez")
    mt = csv("metricas_modelo_final.csv", index_col="metrica").drop(index="F1")
    acaso = {"AUC-ROC": 0.5, "AUC-PR": R["taxa_a_pedido"], "Acur. balanceada": 0.5}
    fig = go.Figure()
    y = list(mt.index)
    fig.add_trace(go.Scatter(x=mt.treino, y=y, mode="markers", name="Treino (ajuste)",
                             marker=dict(color="white", size=11, line=dict(color=CINZA, width=2))))
    fig.add_trace(go.Scatter(x=mt.cv, y=y, mode="markers", name="CV no treino",
                             marker=dict(color=AZUL, size=11)))
    fig.add_trace(go.Scatter(
        x=mt.teste, y=y, mode="markers+text", name="Teste (IC 95%)",
        marker=dict(color=LARANJA, size=12), text=[br(v) for v in mt.teste],
        textposition="top center",
        error_x=dict(type="data", symmetric=False, array=mt.ic_sup - mt.teste,
                     arrayminus=mt.teste - mt.ic_inf, color=LARANJA, thickness=2)))
    fig.add_trace(go.Scatter(x=[acaso.get(m) for m in y], y=y, mode="markers", name="Acaso",
                             marker=dict(symbol="line-ns", size=14, color=TEXTO,
                                         line=dict(width=2, color=TEXTO))))
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(range=[0.38, 0.8], title="valor da métrica")
    st.plotly_chart(layout(fig, 360), width="stretch")

    (vn, fp), (fn, vp) = R["matriz_confusao"]
    col1, col2, col3 = st.columns(3)
    fig = go.Figure(go.Heatmap(
        z=[[vn, fp], [fn, vp]], x=["previsto: outro motivo", "previsto: a pedido"],
        y=["real: outro motivo", "real: a pedido"], colorscale=[[0, "#eef4fc"], [1, AZUL]],
        showscale=False, text=[[mil(vn), mil(fp)], [mil(fn), mil(vp)]], texttemplate="%{text}",
        textfont=dict(size=16)))
    fig.update_yaxes(autorange="reversed")
    col1.plotly_chart(layout(fig, 320, title=f"Matriz de confusão (limiar {br(R['limiar'], 2)})"),
                      width="stretch")
    roc = csv("roc_teste.csv")
    recall_op, fpr_op = vp / (vp + fn), fp / (fp + vn)
    fig = go.Figure([
        go.Scatter(x=roc.fpr, y=roc.tpr, mode="lines", line=dict(color=AZUL, width=2),
                   name=f"modelo (AUC {br(mt.loc['AUC-ROC', 'teste'])})"),
        go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color=CINZA, dash="dot"),
                   name="acaso"),
        go.Scatter(x=[fpr_op], y=[recall_op], mode="markers", name="limiar escolhido",
                   marker=dict(color=LARANJA, size=12))])
    fig.update_xaxes(title="FPR", range=[0, 1])
    fig.update_yaxes(title="TPR (recall)", range=[0, 1])
    col2.plotly_chart(layout(fig, 320, title="Curva ROC"), width="stretch")
    pr = csv("pr_teste.csv")
    prec_op = vp / (vp + fp)
    fig = go.Figure([
        go.Scatter(x=pr.recall, y=pr.precisao, mode="lines", line=dict(color=AZUL, width=2),
                   name=f"modelo (AUC-PR {br(mt.loc['AUC-PR', 'teste'])})"),
        go.Scatter(x=[0, 1], y=[R["taxa_a_pedido"]] * 2, mode="lines",
                   line=dict(color=CINZA, dash="dot"), name="base"),
        go.Scatter(x=[recall_op], y=[prec_op], mode="markers", name="limiar escolhido",
                   marker=dict(color=LARANJA, size=12))])
    fig.update_xaxes(title="Recall", range=[0, 1])
    fig.update_yaxes(title="Precisão", range=[0.35, 1])
    col3.plotly_chart(layout(fig, 320, title="Curva precisão × recall"), width="stretch")
    st.markdown(
        "A CV cai dentro do IC do teste: o processo de escolha não foi otimista. O treino fica "
        "~0,10 acima (sobreajuste moderado). Útil para estudar padrões, fraco para um caso individual.")

# ------------------------------------------------------------------ 7. Equidade
with abas[6]:
    st.subheader("Avaliação por grupo no teste: a ordenação é parecida, o ponto de corte não")
    gr = csv("metricas_por_grupo.csv")
    opcoes_grupo = {"sexo": "Sexo", "raca_cor": "Raça/cor", "deficiencia": "Deficiência",
                    "faixa_etaria": "Faixa etária", "sexo × raca_cor": "Sexo × raça/cor"}
    c1, c2, c3 = st.columns([1.2, 1.2, 1])
    atrib = c1.selectbox("Atributo", list(opcoes_grupo), format_func=opcoes_grupo.get)
    NOMES_METRICA = {"recall": "Recall (1 − FNR)", "FPR": "FPR", "AUC-ROC": "AUC-ROC",
                     "precisão": "Precisão"}
    metrica = c2.selectbox("Métrica", list(NOMES_METRICA), format_func=NOMES_METRICA.get)
    n_min = c3.slider("n mínimo no teste", 0, 200, 30, step=10)
    d = gr[(gr.atributo == atrib) & (gr.n >= n_min)]
    if atrib == "faixa_etaria":
        d = d.set_index("grupo").loc[[g for g in ORDENS["faixa_etaria"] if g in set(d.grupo)]
                                     ].reset_index()
    um = d[d.metrica == metrica]
    rot = [f"{g} (n = {mil(int(n))})" for g, n in zip(um.grupo, um.n)]
    geral = gr[(gr.atributo == "geral")].set_index("metrica")
    col1, col2 = st.columns(2)
    fig = go.Figure()
    for r_, yv in zip(um.itertuples(), rot):
        fig.add_trace(go.Scatter(x=[r_.a_pedido, r_.previstos], y=[yv, yv], mode="lines",
                                 line=dict(color=CINZA_CLARO, width=4), showlegend=False,
                                 hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=um.a_pedido, y=rot, mode="markers", name="% real a pedido",
                             marker=dict(color="white", size=12, line=dict(color=CINZA, width=2)),
                             hovertemplate="real: %{x:.1f}%<extra></extra>"))
    fig.add_trace(go.Scatter(x=um.previstos, y=rot, mode="markers", name="% marcados pelo modelo",
                             marker=dict(color=LARANJA, size=12),
                             hovertemplate="previsto: %{x:.1f}%<extra></extra>"))
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(title="% \"a pedido\"", range=[0, 80])
    col1.plotly_chart(layout(fig, max(320, 45 * len(um) + 120), title="Taxa real × marcados"),
                      width="stretch")
    fig = go.Figure(go.Scatter(
        x=um.valor, y=rot, mode="markers", marker=dict(color=AZUL, size=11),
        error_x=dict(type="data", symmetric=False, array=um.ic_sup - um.valor,
                     arrayminus=um.valor - um.ic_inf, color=AZUL, thickness=2),
        hovertemplate="%{x:.2f}<extra></extra>"))
    # Rótulo com o valor e acima da área do gráfico, como na aba Dados: dentro dela ele caía
    # na altura do primeiro grupo e parecia um rótulo daquele ponto.
    v_geral = geral.loc[metrica, "valor"]
    fig.add_vline(v_geral, line_dash="dash", line_color=CINZA,
                  annotation_text=f"geral {br(v_geral, 2)}", annotation_position="top")
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(range=[0, 1] if metrica != "AUC-ROC" else [0.4, 1],
                     title=f"{NOMES_METRICA[metrica]} (IC 95%)")
    col2.plotly_chart(layout(fig, max(320, 45 * len(um) + 120),
                             title=f"{NOMES_METRICA[metrica]} por grupo"),
                      width="stretch")
    st.markdown(
        "- Com um limiar único, **mulheres** e **jovens** são marcados \"a pedido\" bem acima da "
        "taxa real; homens e pessoas acima de 40 anos, na taxa real ou abaixo.\n"
        "- Recall e FPR diferem entre os grupos: o modelo **não atende à igualdade de oportunidade "
        "nem à de chances**.\n"
        "- Grupos pequenos (Indígena, com deficiência) têm IC largos. No grupo Indígena, AUC alta e "
        "quase ninguém marcado: coerente com a demissão em massa de um empregador.")

# ------------------------------------------------------------------ 8. Conclusão
with abas[7]:
    st.subheader("Conclusões e limitações")
    c1, c2 = st.columns(2)
    c1.markdown(
        "**O que fizemos**\n\n"
        "- Pipeline único (pré-processamento → seleção → modelo → limiar), sem vazamento.\n"
        "- Comparação de 9 modelos com Friedman, Wilcoxon e t corrigido de Nadeau e Bengio.\n"
        "- Busca de hiperparâmetros avaliada por nested CV; limiar ajustado só no treino.\n"
        "- Teste usado uma vez, com IC por bootstrap e avaliação por grupo.")
    c2.markdown(
        "**Limitações**\n\n"
        "- Sinal fraco: AUC ≈ 0,63–0,65. Falta o tempo de casa.\n"
        "- Um mês e um estado; demissões em massa sem identificador da empresa.\n"
        "- Tratamento desigual por sexo e idade no limiar único.\n"
        "- **Uso:** só estudos agregados. Não usar para decidir sobre pessoas.")

# ------------------------------------------------------------------ Vídeo
with abas[8]:
    st.subheader("Vídeo de apresentação")
    # Na largura inteira o player passaria da altura da tela: a coluna do meio o mantém visível.
    st.columns([1, 4, 1])[1].video("https://www.youtube.com/watch?v=afmIWr6iXO8")

# ------------------------------------------------------------------ Model card
with abas[9]:
    # O PDF entregue é a fonte de verdade: o app só o exibe, sem copiar o texto. O caminho
    # model_card/model_card.pdf é o mesmo no repositório de trabalho e no público (publicar.py),
    # então o app o encontra localmente e no deploy, que clona o repositório.
    PDF_CARD = Path(__file__).parent.parent / "model_card" / "model_card.pdf"
    if PDF_CARD.exists():
        st.download_button("Baixar o PDF", PDF_CARD.read_bytes(), file_name="model_card.pdf",
                           mime="application/pdf", icon=":material/download:")
        st.pdf(PDF_CARD, height=900, alt="Model card do modelo final, no formato de Mitchell et al.")
    else:
        st.info(f"Model card não encontrado em `{PDF_CARD.relative_to(PDF_CARD.parents[2])}`.")

# ------------------------------------------------------------------ Simulador
with abas[10]:
    st.subheader("Simulador de perfis")
    st.warning(
        "Ferramenta para **explorar perfis**, não para decidir sobre pessoas. O modelo tem sinal "
        "fraco (AUC ≈ 0,65 no teste) e trata grupos de forma desigual (aba 7). Ele só se aplica a "
        "desligamentos que já aconteceram.")
    op = js("opcoes_simulador.json")
    rotulos = {
        "idade": "Idade", "salario": "Salário (R$)", "horas_contratuais": "Horas contratuais",
        "escolaridade": "Escolaridade", "sexo": "Sexo", "raca_cor": "Raça/cor",
        "deficiencia": "Deficiência", "setor": "Setor (CNAE)",
        "ocupacao_subgrupo": "Ocupação (subgrupo CBO)", "municipio": "Município",
        "categoria": "Tipo de contrato", "tipo_estab": "Tipo de estabelecimento",
        "trab_parcial": "Jornada parcial", "unidade_salario": "Unidade do salário",
        "tamanho_estab": "Tamanho do estabelecimento"}
    entrada = {}
    colunas = st.columns(3)
    for i, (col, rotulo_) in enumerate(rotulos.items()):
        o = op[col]
        alvo = colunas[i % 3]
        if o["tipo"] == "numerico":
            passo = 50.0 if col == "salario" else 1.0
            entrada[col] = alvo.number_input(
                rotulo_, min_value=float(o["min"]), max_value=float(o["max"]),
                value=float(o["padrao"]), step=passo)
        else:
            opcoes_ = o["opcoes"]
            if col == "escolaridade":
                opcoes_ = [e for e in ORDENS["escolaridade"] if e in opcoes_]
            entrada[col] = alvo.selectbox(rotulo_, opcoes_, index=opcoes_.index(o["padrao"]))
    # Atributos que o pré-processador descarta: preenchidos com o valor mais comum do treino.
    for col, o in op.items():
        entrada.setdefault(col, o["padrao"])
    X = pd.DataFrame([entrada])[list(op)]
    m = modelo()
    proba = float(m.predict_proba(X)[0, 1])
    limiar = R["limiar"]
    c1, c2 = st.columns([1, 2])
    c1.metric("Probabilidade de \"a pedido\"", pct(proba))
    c1.metric("Classe no limiar " + br(limiar, 2), "a pedido" if proba >= limiar else "outro motivo")
    fig = go.Figure(go.Bar(x=[proba], y=[""], orientation="h", marker_color=LARANJA,
                           hovertemplate="%{x:.1%}<extra></extra>"))
    fig.add_vline(limiar, line_color=TEXTO, line_width=2, annotation_text=f"limiar {br(limiar, 2)}")
    fig.add_vline(R["taxa_a_pedido"], line_dash="dot", line_color=CINZA,
                  annotation_text="taxa da base", annotation_position="bottom")
    fig.update_xaxes(range=[0, 1], tickformat=".0%")
    c2.plotly_chart(layout(fig, 170, showlegend=False), width="stretch")
