"""Explorador interativo: diagrama cor-cor / PCA  ->  fotoespectros.

Uso (os conjuntos também podem ser adicionados pela página):
  python explorador_cores.py
  python explorador_cores.py splus=amostra.csv burst=magnitudes_burst.csv
  python explorador_cores.py bagpipes=fluxos_bagpipes_burst.csv --fluxo mujy
Depois abra http://127.0.0.1:8050
"""
import argparse
from itertools import combinations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import Dash, Input, Output, State, ctx, dcc, html, no_update
from sklearn.decomposition import PCA

# Bandas do S-PLUS e comprimentos de onda aproximados (Angstrom)
BANDAS = {"u": 3536, "J0378": 3770, "J0395": 3940, "J0410": 4094,
          "J0430": 4292, "g": 4751, "J0515": 5133, "r": 6258,
          "J0660": 6614, "i": 7690, "J0861": 8611, "z": 8831}
NOMES = list(BANDAS)
ONDAS = np.array(list(BANDAS.values()))
CORES = ["#555555", "#1f77b4", "#2ca02c", "#9467bd", "#ff7f0e"]
CORES_SEL = {"A": "#d62728", "B": "#000000"}
MAX_PONTOS = 10000   # pontos desenhados por conjunto
MAX_LINHAS = 30      # espectros individuais por conjunto

# Preencha se a detecção automática falhar: {"r": "nome_da_coluna", ...}
MAPA_MANUAL = {}


def normaliza(nome):
    """'mag_aper_3_J0378_corr' -> 'j0378'; 'rSDSS' -> 'r'."""
    n = str(nome).lower()
    for trecho in ("mag_aper_3_", "mag_", "flux_", "fluxo_", "splus_",
                   "splus/", "_corr", "_sdss", "sdss", "_java", "java"):
        n = n.replace(trecho, "")
    num = n[1:].lstrip("0")   # 'f0378' ou 'f378' -> '378'
    if n.startswith("f") and num in ("378", "395", "410", "430",
                                     "515", "660", "861"):
        n = "j0" + num
    return n.removesuffix(".dat")


def acha_colunas(df):
    mapa = {}
    for banda in NOMES:
        if banda in MAPA_MANUAL:
            mapa[banda] = MAPA_MANUAL[banda]
            continue
        cand = [c for c in df.columns
                if normaliza(c) == banda.lower()
                and not str(c).lower().startswith(("e_", "err", "a_"))]
        # 'z' pode ser o redshift: se houver uma banda z explícita, use-a
        cand.sort(key=lambda c: (not str(c).endswith("_corr"), len(c) == 1))
        if not cand:
            raise ValueError(f"Banda {banda} não encontrada. Colunas: "
                             f"{list(df.columns)}\nPreencha MAPA_MANUAL.")
        mapa[banda] = cand[0]
    print("Colunas usadas:", mapa)
    return mapa


def carrega(caminho, fluxo):
    """Devolve (tabela original, matriz N x 12 de magnitudes AB)."""
    ler = pd.read_parquet if caminho.endswith(".parquet") else pd.read_csv
    df = ler(caminho)
    mapa = acha_colunas(df)
    m = df[[mapa[b] for b in NOMES]].to_numpy(dtype=float, copy=True)
    if fluxo == "mujy":
        m = -2.5 * np.log10(np.where(m > 0, m, np.nan)) + 23.9
    elif fluxo == "flam":   # erg/s/cm2/A -> AB (usa lambda efetivo)
        fnu = m * ONDAS**2 / 2.998e18
        m = -2.5 * np.log10(np.where(fnu > 0, fnu, np.nan)) - 48.6
    m[~np.isfinite(m) | np.isclose(np.abs(m), 99)] = np.nan
    return df, m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("conjuntos", nargs="*", help="nome=arquivo (opcional)")
    ap.add_argument("--fluxo", choices=["mujy", "flam"],
                    help="unidade, para arquivos cujo nome comece com 'bag'")
    args = ap.parse_args()

    dados, modelo = [], {}

    def adiciona(nome, caminho, unidade=None):
        if not nome or nome in [d["nome"] for d in dados]:
            raise ValueError("Dê um nome novo ao conjunto.")
        df, mags = carrega(caminho, unidade)
        cores = mags[:, :-1] - mags[:, 1:]          # cores adjacentes
        ok = np.isfinite(cores).all(axis=1)
        if "pca" not in modelo:                     # ajustada no 1o conjunto
            modelo["pca"] = PCA(n_components=2).fit(cores[ok])
        pc = np.full((len(cores), 2), np.nan)
        pc[ok] = modelo["pca"].transform(cores[ok])
        amostra = np.random.default_rng(42).permutation(len(df))[:MAX_PONTOS]
        usadas = [d["cor"] for d in dados]
        cor = next((c for c in CORES if c not in usadas),
                   CORES[len(dados) % len(CORES)])
        dados.append({"cor": cor, "nome": nome, "df": df, "mags": mags, "pc": pc,
                      "amostra": amostra})

    for item in args.conjuntos:
        nome, caminho = item.split("=", 1)
        adiciona(nome, caminho,
                 args.fluxo if nome.lower().startswith("bag") else None)

    eixos = [f"{a} - {b}" for a, b in combinations(NOMES, 2)] + ["PC1", "PC2"]

    def valores(d, eixo, idx):
        if eixo.startswith("PC"):
            return d["pc"][idx, int(eixo[2]) - 1]
        a, b = eixo.split(" - ")
        return d["mags"][idx, NOMES.index(a)] - d["mags"][idx, NOMES.index(b)]

    app = Dash(__name__)
    def nomes():
        return [d["nome"] for d in dados]
    menu = lambda i, v, op: dcc.Dropdown(op, v, id=i, clearable=False,
                                         style={"width": "160px"})
    linha = {"display": "flex", "gap": "12px", "alignItems": "center",
             "flexWrap": "wrap"}
    app.layout = html.Div([
        html.Div([
            dcc.Input(id="novo_nome", placeholder="nome", debounce=False),
            dcc.Input(id="novo_caminho", style={"width": "450px"},
                      placeholder="caminho do CSV/parquet no servidor"),
            menu("unidade", "mag", ["mag", "mujy", "flam"]),
            html.Button("Adicionar conjunto", id="adicionar"),
            html.Span(id="status"),
        ], style=linha),
        dcc.Store(id="versao", data=0),
        html.Div([
            "X:", menu("x", "g - r", eixos), "Y:", menu("y", "r - i", eixos),
            dcc.Checklist(["normalizar em r"], ["normalizar em r"], id="norm"),
            dcc.Checklist(["cortar outliers"], ["cortar outliers"], id="corte"),
        ], style=linha),
        html.Div([
            "Mostrar primeiro:",
            dcc.Dropdown([], None, id="primeiro", style={"width": "200px"}),
            "Excluir conjunto:",
            dcc.Dropdown([], None, id="alvo_excluir", style={"width": "200px"}),
            html.Button("Excluir", id="excluir"),
        ], style=linha),
        html.Div([
            "Painel direito:",
            dcc.RadioItems(["fotoespectro", "histograma"], "fotoespectro",
                           id="painel", inline=True),
            "Cor do histograma:", menu("cor_hist", "g - r", eixos),
        ], style=linha),
        html.Div([
            "Tamanho do ponto:",
            html.Div(dcc.Slider(2, 12, 1, value=5, id="tam",
                                marks={2: "2", 7: "7", 12: "12"}),
                     style={"width": "250px"}),
            "Opacidade:",
            html.Div(dcc.Slider(0.1, 1, 0.1, value=0.5, id="opac",
                                marks={0.1: "0.1", 0.5: "0.5", 1: "1"}),
                     style={"width": "250px"}),
        ], style=linha),
        html.Div([
            "A vem de:", menu("fonte_A", None, []),
            "B vem de:", menu("fonte_B", None, []),
            "Laço seleciona:",
            dcc.RadioItems(["A", "B"], "A", id="ativa", inline=True),
            html.Button("Limpar seleção ativa", id="limpar"),
            html.Button("Salvar seleções (CSV)", id="salvar"),
            dcc.Download(id="arquivo"),
        ], style=linha),
        html.Div([
            dcc.Graph(id="mapa", style={"height": "70vh", "flex": 1}),
            dcc.Graph(id="espectro", style={"height": "70vh", "flex": 1}),
        ], style={"display": "flex", "flexWrap": "wrap"}),
        dcc.Store(id="selecao", data={"A": [], "B": []}),
    ], style={"fontFamily": "sans-serif"})

    @app.callback(
        Output("versao", "data"), Output("status", "children"),
        Output("fonte_A", "options"), Output("fonte_B", "options"),
        Output("fonte_A", "value"), Output("fonte_B", "value"),
        Output("primeiro", "options"), Output("primeiro", "value"),
        Output("alvo_excluir", "options"), Output("alvo_excluir", "value"),
        Output("selecao", "data", allow_duplicate=True),
        Input("adicionar", "n_clicks"), Input("excluir", "n_clicks"),
        State("novo_nome", "value"), State("novo_caminho", "value"),
        State("unidade", "value"), State("fonte_A", "value"),
        State("fonte_B", "value"), State("primeiro", "value"),
        State("alvo_excluir", "value"), State("selecao", "data"),
        State("versao", "data"), prevent_initial_call="initial_duplicate")
    def atualiza(_, __, nome, caminho, unidade, a, b, primeiro, fora, sel,
                 versao):
        aviso, nova_sel = "", no_update
        if ctx.triggered_id == "adicionar":
            try:
                adiciona((nome or "").strip(), (caminho or "").strip(),
                         None if unidade == "mag" else unidade)
                b = nome.strip()      # o novo conjunto vai para B
                aviso = f"'{b}' adicionado"
            except Exception as erro:  # mostra o problema na própria página
                aviso = f"Erro: {erro}"
        elif ctx.triggered_id == "excluir" and fora in nomes():
            r = nomes().index(fora)
            del dados[r]              # sai da memória; o arquivo fica intacto
            if not dados:
                modelo.clear()        # a PCA é reajustada no próximo conjunto
            # descarta a seleção do excluído e renumera as demais
            nova_sel = {letra: [[k - (k > r), i] for k, i in pts if k != r]
                        for letra, pts in sel.items()}
            aviso = f"'{fora}' excluído"
        op = nomes()
        a = a if a in op else (op[0] if op else None)
        b = b if b in op else (op[-1] if op else None)
        primeiro = primeiro if primeiro in op else None
        return (versao + 1, aviso, op, op, a, b, op, primeiro, op, None,
                nova_sel)

    @app.callback(Output("selecao", "data"),
                  Input("mapa", "selectedData"), Input("limpar", "n_clicks"),
                  State("ativa", "value"), State("fonte_A", "value"),
                  State("fonte_B", "value"), State("selecao", "data"),
                  prevent_initial_call=True)
    def guarda(laco, _, ativa, fonte_a, fonte_b, sel):
        if ctx.triggered_id == "limpar":
            return {**sel, ativa: []}
        if not laco or not laco.get("points"):
            return no_update
        fonte = fonte_a if ativa == "A" else fonte_b
        if fonte is None:
            return no_update
        alvo = nomes().index(fonte)
        pontos = [p["customdata"] for p in laco["points"]
                  if "customdata" in p and p["customdata"][0] == alvo]
        return {**sel, ativa: pontos} if pontos else no_update

    @app.callback(Output("mapa", "figure"), Input("x", "value"),
                  Input("y", "value"), Input("selecao", "data"),
                  Input("ativa", "value"), Input("fonte_A", "value"),
                  Input("fonte_B", "value"), Input("versao", "data"), Input("tam", "value"),
                  Input("opac", "value"), Input("corte", "value"),
                  Input("primeiro", "value"))
    def desenha_mapa(x, y, sel, ativa, fonte_a, fonte_b, _, tam, opac, corte, primeiro):
        fig = go.Figure()
        fonte = fonte_a if ativa == "A" else fonte_b
        alvo = nomes().index(fonte) if fonte else None
        # o conjunto selecionável é desenhado por cima; os outros, apagados
        topo = nomes().index(primeiro) if primeiro in nomes() else alvo
        for k in sorted(range(len(dados)), key=lambda k: k == topo):
            d = dados[k]
            idx = d["amostra"]
            op = opac if k == alvo else opac * 0.5
            fig.add_scattergl(
                x=valores(d, x, idx), y=valores(d, y, idx), mode="markers",
                name=d["nome"], legendrank=1 if k == topo else 2,
                customdata=[[k, int(i)] for i in idx],
                marker=dict(size=tam, color=d["cor"], opacity=op),
                # o laço não deve apagar os pontos não selecionados
                unselected=dict(marker=dict(opacity=op)), hoverinfo="name")
        for letra, pontos in sel.items():
            if pontos:
                fig.add_scattergl(
                    x=[valores(dados[k], x, i) for k, i in pontos],
                    y=[valores(dados[k], y, i) for k, i in pontos],
                    mode="markers", name="seleção " + letra,
                    marker=dict(size=tam + 2, color=CORES_SEL[letra]))
        fig.update_layout(xaxis_title=x, yaxis_title=y, dragmode="lasso",
                          uirevision=f"{x}{y}{corte}", template="plotly_white",
                          legend=dict(orientation="h", y=1.08,
                                      itemsizing="constant"))
        if corte and dados:
            # limites: percentis 0,5-99,5 de cada conjunto, com margem
            for eixo, atualiza_eixo in ((x, fig.update_xaxes),
                                        (y, fig.update_yaxes)):
                lim = [np.nanpercentile(valores(d, eixo, d["amostra"]),
                                        [0.5, 99.5]) for d in dados]
                lo, hi = np.nanmin(lim), np.nanmax(lim)
                folga = 0.05 * (hi - lo)
                atualiza_eixo(range=[lo - folga, hi + folga])
        return fig

    @app.callback(Output("espectro", "figure"), Input("selecao", "data"),
                  Input("norm", "value"), Input("painel", "value"),
                  Input("cor_hist", "value"), Input("fonte_A", "value"),
                  Input("fonte_B", "value"), Input("corte", "value"),
                  Input("versao", "data"), Input("primeiro", "value"))
    def desenha_espectro(sel, norm, painel, cor_hist, fonte_a, fonte_b,
                         corte, _, primeiro):
        if painel == "histograma":
            return histograma(sel, cor_hist, corte, primeiro)
        fig = go.Figure()
        for letra, pontos in sel.items():
            if not pontos:
                continue
            d = dados[pontos[0][0]]
            idx = [i for _, i in pontos]
            m = d["mags"][idx]
            if norm:
                m = m - m[:, [NOMES.index("r")]]
            cor = CORES_SEL[letra]
            for j in np.random.default_rng(0).permutation(len(idx))[:MAX_LINHAS]:
                fig.add_scatter(x=ONDAS, y=m[j], mode="lines", opacity=0.25,
                                line=dict(color=cor, width=1), showlegend=False,
                                text=NOMES,
                                hovertemplate="%{text}: %{y:.2f}<br>"
                                f"{letra}: {d['nome']} linha {idx[j]}"
                                "<extra></extra>")
            med = pd.DataFrame(m).median().to_numpy()
            fig.add_scatter(x=ONDAS, y=med, mode="lines+markers", text=NOMES,
                            name=f"{letra}: {d['nome']} (mediana, N={len(idx)})",
                            line=dict(color=cor, width=3),
                            hovertemplate="%{text} (%{x} Å): %{y:.2f}")
        vazio = not any(sel.values())
        fig.update_layout(
            template="plotly_white", showlegend=True,
            legend=dict(orientation="h", y=1.08),
            xaxis=dict(title="Filtro", tickvals=ONDAS, ticktext=NOMES,
                       tickangle=-90),
            yaxis=dict(title="m - r" if norm else "mag AB",
                       autorange="reversed"),
            title="Selecione pontos com o laço" if vazio else None)
        return fig

    def histograma(sel, cor, corte, primeiro):
        """Todos os conjuntos (linhas) e, se houver, as seleções (barras)."""
        fig = go.Figure()
        # o conjunto escolhido vem primeiro, preenchido
        ordem = sorted(dados, key=lambda d: d["nome"] != primeiro)
        series = []
        for d in ordem:
            v = valores(d, cor, slice(None))
            series.append((d["nome"], v[np.isfinite(v)], d["cor"], "linha",
                           d["nome"] == primeiro))
        for letra, pontos in sel.items():
            if pontos:
                d = dados[pontos[0][0]]
                v = valores(d, cor, [i for _, i in pontos])
                series.append((f"seleção {letra} ({d['nome']})",
                               v[np.isfinite(v)], CORES_SEL[letra],
                               "barra", False))
        series = [t for t in series if len(t[1])]
        if series:
            p = [0.5, 99.5] if corte else [0, 100]
            lim = np.array([np.percentile(t[1], p) for t in series])
            bordas = np.linspace(lim[:, 0].min(), lim[:, 1].max(), 61)
            centros = (bordas[:-1] + bordas[1:]) / 2
            for nome, v, tinta, tipo, cheio in series:
                y = np.histogram(v, bordas)[0] / len(v)
                rotulo = f"{nome}: N={len(v)}, med={np.median(v):.2f}"
                if tipo == "linha":
                    fig.add_scatter(x=centros, y=y, name=rotulo, mode="lines",
                                    line=dict(color=tinta, shape="hvh",
                                              width=3 if cheio else 2),
                                    fill="tozeroy" if cheio else None)
                else:
                    fig.add_bar(x=centros, y=y, name=rotulo, opacity=0.4,
                                width=bordas[1] - bordas[0],
                                marker_color=tinta)
        fig.update_layout(template="plotly_white", barmode="overlay",
                          showlegend=True, legend=dict(orientation="h", y=1.15),
                          xaxis_title=cor, yaxis_title="fração de objetos")
        return fig

    @app.callback(Output("arquivo", "data"), Input("salvar", "n_clicks"),
                  State("selecao", "data"), prevent_initial_call=True)
    def salva(_, sel):
        partes = [dados[p[0][0]]["df"].iloc[[i for _, i in p]]
                  .assign(selecao=letra, conjunto=dados[p[0][0]]["nome"])
                  for letra, p in sel.items() if p]
        if not partes:
            return no_update
        return dcc.send_data_frame(pd.concat(partes).to_csv, "selecao.csv",
                                   index_label="linha")

    app.run(debug=False, port=8050)


if __name__ == "__main__":
    main()
