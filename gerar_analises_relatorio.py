"""
gerar_analises_relatorio.py
===========================
Script autocontido para gerar localmente (a partir dos CSVs da Praso) todas as
estatísticas, tabelas LaTeX e figuras em alta resolução (300 dpi) para completar
as seções faltantes do relatório (Seções II.A.1, II.A.2, II.A.3, II.A.4, II.A.5
e II.B.3).

Uso:
    python gerar_analises_relatorio.py

Saídas:
    - figuras_relatorio/*.png (gráficos prontos para \\includegraphics no LaTeX)
    - relatorio_tabelas_eda.txt (tabelas descritivas e verificações de consistência)
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ---------------------------------------------------------------------------
# Configurações visuais (estilo artigo IEEE)
# ---------------------------------------------------------------------------
OUT_DIR = "figuras_relatorio"
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams.update({
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8.5,
    "figure.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

ORDEM_IDADE = [
    "(0, 25]", "(25, 50]", "(50, 100]", "(100, 150]", "(150, 250]",
    "(250, 350]", "(350, 450]", "(450, 600]", "(600, 750]", "(750, 900]",
    "(900, 1150]", "(1150, 1300]", "(1300, 1600]", "(1600, 2000]", "(2000, 2400]",
    "(2400, 3000]", "(3000, 4000]", "(4000, 5000]", "(5000, 8000]", "(8000, 25000]",
]

ORDEM_ATRASO = [
    "(-100, 0]", "(0, 2]", "(2, 4]", "(4, 6]", "(6, 10]",
    "(10, 15]", "(15, 30]", "(30, 60]", "(60, 10000000]",
]
LABELS_ATRASO = [
    "Em dia", "(0,2]", "(2,4]", "(4,6]", "(6,10]",
    "(10,15]", "(15,30]", "(30,60]", ">60",
]


def parse_midpoint(valor, cap_upper=None):
    """Converte strings de intervalo '(a, b]' para o ponto médio numérico."""
    if pd.isna(valor):
        return np.nan
    s = (
        str(valor)
        .replace("(-100, 0]", "[0, 0]")
        .replace("(60, 10000000]", "(60, 360]")
        .replace("(2000, 10000000]", "(2000, 5000]")
    )
    try:
        a_str, b_str = s.strip("()[] ").split(",")
        a, b = float(a_str), float(b_str)
        if cap_upper is not None and b > cap_upper:
            b = cap_upper
        return (a + b) / 2.0
    except Exception:
        return np.nan


def main():
    df_app = pd.read_csv("credito_aplicacao_clientes_final.csv")
    df_comp = pd.read_csv("credito_comportamental_pedidos_final.csv")

    media_geral = df_app["inadimplente"].mean() * 100
    linhas_txt = []

    def log(msg=""):
        print(msg)
        linhas_txt.append(str(msg))

    # =========================================================================
    # 1. SEÇÃO II.B.3 — DETECÇÃO DE DUPLICATAS E INTEGRIDADE REFERENCIAL
    # =========================================================================
    log("=" * 72)
    log("SECAO II.B.3 — VERIFICACAO DE DUPLICATAS E CONSISTENCIA")
    log("=" * 72)
    dup_id_app = int(df_app["id_cliente"].duplicated().sum())
    dup_row_app = int(df_app.duplicated().sum())
    dup_id_ped = int(df_comp["id_pedido"].duplicated().sum())
    n_cli_comp = int(df_comp["id_cliente"].nunique())
    orfaos = int((~df_comp["id_cliente"].isin(df_app["id_cliente"])).sum())

    log(f"Base Aplicacao: {len(df_app)} linhas | id_cliente duplicados: {dup_id_app} | linhas 100% duplicadas: {dup_row_app}")
    log(f"Base Comportamental: {len(df_comp)} pedidos | id_pedido duplicados: {dup_id_ped} | clientes unicos: {n_cli_comp} | orfaos: {orfaos}")

    # Auditoria de inconsistências (Google Maps)
    log("\n--- Verificacao Google Maps (checar coerencia com Secao II.A.2) ---")
    log("Valores de google_maps_avaliacao:")
    log(df_app["google_maps_avaliacao"].value_counts(dropna=False).to_string())
    flag_gmaps = (
        df_app["google_maps_contagem_avaliacoes"].notnull()
        | df_app["google_maps_avaliacao"].notnull()
    ).astype(int)
    gmaps_web = df_app["google_maps_tem_website"].fillna(0).astype(int)
    log(f"flag_possui_gmaps == google_maps_tem_website.fillna(0)? {(flag_gmaps == gmaps_web).all()}")

    # =========================================================================
    # 2. SEÇÃO II.A.1 — ESTATÍSTICAS DESCRITIVAS E VALORES ÚNICOS POR COLUNA
    # =========================================================================
    log("\n" + "=" * 72)
    log("SECAO II.A.1 — ESTATISTICAS DESCRITIVAS E VALORES UNICOS")
    log("=" * 72)
    log("\n[Base de Aplicacao — 3.000 clientes, 19 colunas]")
    for col in df_app.columns:
        s = df_app[col]
        n_u = int(s.nunique(dropna=True))
        n_null = int(s.isna().sum())
        pct_null = n_null / len(df_app) * 100
        if col in (
            "serasa_contagem_negativacoes",
            "serasa_contagem_protestos",
            "serasa_socio_tem_negativacao",
            "inadimplente",
        ):
            resumo = (
                f"min={s.min():.0f}, med={s.median():.1f}, media={s.mean():.2f}, "
                f"dp={s.std():.2f}, max={s.max():.0f}"
            )
        elif col == "capital_social":
            m = s.apply(lambda v: parse_midpoint(v, cap_upper=20_000_000))
            resumo = (
                f"moda={s.mode().iloc[0]}, med~R${m.median():,.0f}, "
                f"IQR=[R${m.quantile(0.25):,.0f}; R${m.quantile(0.75):,.0f}]"
            )
        elif col == "idade_cnpj":
            m = s.apply(parse_midpoint)
            resumo = (
                f"moda={s.mode().iloc[0]}, med~{m.median():.0f}d, "
                f"IQR=[{m.quantile(0.25):.0f}; {m.quantile(0.75):.0f}]d"
            )
        elif col == "id_cliente":
            resumo = "identificador unico (0 duplicados)"
        else:
            vc = s.value_counts(dropna=True)
            top = f"{vc.index[0]} ({vc.iloc[0]} / {vc.iloc[0]/len(s)*100:.1f}%)" if len(vc) else "-"
            resumo = f"moda: {top}"
        log(f"{col:34s} | unicos={n_u:4d} | nulos={n_null:4d} ({pct_null:5.1f}%) | {resumo}")

    log("\n[Base Comportamental — pedidos]")
    for col in df_comp.columns:
        s = df_comp[col]
        n_u = int(s.nunique(dropna=True))
        n_null = int(s.isna().sum())
        if col == "valor":
            m = s.apply(parse_midpoint)
            resumo = f"moda={s.mode().iloc[0]}, med~R${m.median():.0f}, media~R${m.mean():.0f}"
        elif col == "atraso":
            m = s.apply(parse_midpoint)
            resumo = f"moda={s.mode().iloc[0]}, med~{m.median():.1f}d, media~{m.mean():.1f}d"
        elif col == "data_entrega":
            dt = pd.to_datetime(s, errors="coerce")
            resumo = f"intervalo: {dt.min().date()} a {dt.max().date()}"
        else:
            resumo = f"valores unicos={n_u}"
        log(f"{col:20s} | unicos={n_u:4d} | nulos={n_null:2d} | {resumo}")

    # =========================================================================
    # 3. SEÇÃO II.A.3 — ANÁLISE UNIVARIADA (FIGURAS + TAXAS)
    # =========================================================================
    # Figura 1: Idade do CNPJ (histograma + curva de inadimplência)
    grp_id = df_app.groupby("idade_cnpj")["inadimplente"].agg(["count", "mean"]).reindex(ORDEM_IDADE)
    grp_id["mean_pct"] = grp_id["mean"] * 100

    fig, ax1 = plt.subplots(figsize=(9.2, 4.3))
    x = np.arange(len(ORDEM_IDADE))
    ax1.bar(x, grp_id["count"], color="#b8d0eb", edgecolor="#7aa3cc", alpha=0.85, label="Qtd. de clientes")
    ax1.set_ylabel("Número de clientes", color="#2b5c8f")
    ax1.tick_params(axis="y", labelcolor="#2b5c8f")
    ax1.set_ylim(0, max(grp_id["count"].max() * 1.25, 1))
    ax1.set_xticks(x)
    ax1.set_xticklabels(ORDEM_IDADE, rotation=45, ha="right")
    ax1.set_xlabel("Faixa de idade do CNPJ (dias)")

    ax2 = ax1.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(x, grp_id["mean_pct"], color="#c0392b", marker="o", linewidth=2, markersize=5, label="Taxa de inadimplência (%)")
    ax2.axhline(media_geral, color="#555555", linestyle="--", linewidth=1.2, label=f"Média geral ({media_geral:.1f}%)")
    ax2.set_ylabel("Taxa de inadimplência (%)", color="#c0392b")
    ax2.tick_params(axis="y", labelcolor="#c0392b")
    ax2.set_ylim(0, max(grp_id["mean_pct"].max() * 1.2, 65))

    l1, lb1 = ax1.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax1.legend(l1 + l2, lb1 + lb2, loc="upper center", ncol=3, frameon=True, fontsize=8.5)
    plt.title("Distribuição de Clientes e Taxa de Inadimplência por Faixa de Idade do CNPJ")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig_univariada_idade_cnpj.png"), bbox_inches="tight")
    plt.close()

    # Figura 2: Painel 2x2 (Segmento, Natureza Jurídica, Fonte, Capital Social)
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 8.4))

    # (a) Segmento (n >= 25)
    seg = df_app.groupby("segmento_cliente")["inadimplente"].agg(["count", "mean"])
    seg["mean_pct"] = seg["mean"] * 100
    seg_plot = seg[seg["count"] >= 25].sort_values("mean_pct", ascending=True)
    ax = axes[0, 0]
    ax.barh(
        seg_plot.index,
        seg_plot["mean_pct"],
        color=["#c0392b" if v > media_geral else "#2e86ab" for v in seg_plot["mean_pct"]],
        alpha=0.88,
    )
    ax.axvline(media_geral, color="#333333", linestyle="--", linewidth=1)
    for i, (_, row) in enumerate(seg_plot.iterrows()):
        ax.text(row["mean_pct"] + 0.8, i, f"{row['mean_pct']:.1f}% (n={int(row['count'])})", va="center", fontsize=7.5)
    ax.set_xlim(0, max(seg_plot["mean_pct"].max() + 18, 70))
    ax.set_xlabel("Taxa de inadimplência (%)")
    ax.set_title("(a) Inadimplência por Segmento (n >= 25)")

    # (b) Natureza Jurídica
    nat_map = {
        "213-5 - Empresário (Individual)": "Empresário Individual\n(213-5)",
        "206-2 - Sociedade Empresária Limitada": "Sociedade Ltda.\n(206-2)",
        "230-5 - Empresa Individual de Responsabilidade Limitada (de Natureza Empresária)": "EIRELI\n(230-5)",
    }
    nat_curta = df_app["natureza_juridica"].map(nat_map).fillna("Outras")
    nat = df_app.groupby(nat_curta)["inadimplente"].agg(["count", "mean"]).sort_values("mean", ascending=False)
    nat["mean_pct"] = nat["mean"] * 100
    ax = axes[0, 1]
    bars_n = ax.bar(
        nat.index,
        nat["mean_pct"],
        color=["#c0392b" if v > media_geral else "#2e86ab" for v in nat["mean_pct"]],
        alpha=0.88,
        width=0.55,
    )
    ax.axhline(media_geral, color="#333333", linestyle="--", linewidth=1, label=f"Média ({media_geral:.1f}%)")
    for bar, (_, row) in zip(bars_n, nat.iterrows()):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1.2,
            f"{row['mean_pct']:.1f}%\n(n={int(row['count'])})",
            ha="center",
            va="bottom",
            fontsize=8,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=0.8),
        )
    ax.set_ylim(0, max(nat["mean_pct"].max() + 15, 52))
    ax.set_ylabel("Taxa de inadimplência (%)")
    ax.set_title("(b) Inadimplência por Natureza Jurídica")
    ax.legend(loc="upper right")

    # (c) Fonte de Aquisição
    fonte = df_app.groupby("fonte_cliente")["inadimplente"].agg(["count", "mean"]).sort_values("count", ascending=False)
    fonte["mean_pct"] = fonte["mean"] * 100
    ax = axes[1, 0]
    bars_f = ax.bar(
        fonte.index,
        fonte["mean_pct"],
        color=["#c0392b" if v > media_geral else "#2e86ab" for v in fonte["mean_pct"]],
        alpha=0.88,
        width=0.55,
    )
    ax.axhline(media_geral, color="#333333", linestyle="--", linewidth=1)
    for bar, (_, row) in zip(bars_f, fonte.iterrows()):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1.4,
            f"{row['mean_pct']:.1f}%\n(n={int(row['count'])})",
            ha="center",
            va="bottom",
            fontsize=8,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=0.8),
        )
    ax.set_ylim(0, max(fonte["mean_pct"].max() + 15, 64))
    ax.set_ylabel("Taxa de inadimplência (%)")
    ax.set_title("(c) Inadimplência por Fonte de Aquisição")

    # (d) Capital Social (faixas macro)
    cap_mid = df_app["capital_social"].apply(lambda v: parse_midpoint(v, cap_upper=20_000_000))
    cap_macro = pd.cut(
        cap_mid,
        bins=[-1, 1000, 5000, 15000, 50000, 200000, 1e9],
        labels=["Até R$1k", "R$1k-5k", "R$5k-15k", "R$15k-50k", "R$50k-200k", ">R$200k"],
    )
    cap_g = df_app.groupby(cap_macro, observed=False)["inadimplente"].agg(["count", "mean"])
    cap_g["mean_pct"] = cap_g["mean"] * 100
    ax = axes[1, 1]
    bars_c = ax.bar(
        cap_g.index,
        cap_g["mean_pct"],
        color=["#c0392b" if v > media_geral else "#2e86ab" for v in cap_g["mean_pct"]],
        alpha=0.88,
        width=0.58,
    )
    ax.axhline(media_geral, color="#333333", linestyle="--", linewidth=1)
    for bar, (_, row) in zip(bars_c, cap_g.iterrows()):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1.2,
            f"{row['mean_pct']:.1f}%\n(n={int(row['count'])})",
            ha="center",
            va="bottom",
            fontsize=7.8,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=0.8),
        )
    ax.set_ylim(0, max(cap_g["mean_pct"].max() + 14, 54))
    ax.set_ylabel("Taxa de inadimplência (%)")
    ax.set_title("(d) Inadimplência por Faixa de Capital Social")

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig_univariada_principais.png"), bbox_inches="tight")
    plt.close()

    # Figura 3: Serasa (negativações e credores) + distribuição de atrasos dos pedidos
    df_comp_c = df_comp.dropna(subset=["valor", "atraso"]).copy()
    df_comp_c["data_entrega"] = pd.to_datetime(df_comp_c["data_entrega"], errors="coerce")

    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.1))

    neg_grp = pd.cut(
        df_app["serasa_contagem_negativacoes"],
        bins=[-1, 0, 1, 3, 10, 10000],
        labels=["0", "1", "2-3", "4-10", ">10"],
    )
    ng = df_app.groupby(neg_grp, observed=False)["inadimplente"].agg(["count", "mean"])
    ng["mean_pct"] = ng["mean"] * 100
    ax = axes[0]
    b = ax.bar(
        ng.index,
        ng["mean_pct"],
        color=["#2e86ab" if v <= media_geral else "#c0392b" for v in ng["mean_pct"]],
        alpha=0.88,
    )
    ax.axhline(media_geral, color="#333", linestyle="--", linewidth=1)
    for bar, (_, r) in zip(b, ng.iterrows()):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1.2,
            f"{r['mean_pct']:.1f}%\n(n={int(r['count'])})",
            ha="center",
            fontsize=7.5,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=0.6),
        )
    ax.set_ylim(0, max(ng["mean_pct"].max() + 14, 64))
    ax.set_xlabel("Número de negativações (Serasa)")
    ax.set_ylabel("Taxa de inadimplência (%)")
    ax.set_title("(a) Negativações na Serasa")

    # Top tipos de credores
    tokens_all = df_app["serasa_credores"].dropna().str.split(",").explode().str.strip()
    top_cred_names = tokens_all.value_counts().head(8).index.tolist()
    cred_rows = []
    for tok in top_cred_names:
        mask = df_app["serasa_credores"].fillna("").apply(
            lambda s: tok in [t.strip() for t in s.split(",")] if s else False
        )
        cred_rows.append({"Credor": tok, "n": int(mask.sum()), "inad": df_app.loc[mask, "inadimplente"].mean() * 100})
    df_cr = pd.DataFrame(cred_rows).sort_values("inad", ascending=True)
    ax = axes[1]
    ax.barh(
        df_cr["Credor"],
        df_cr["inad"],
        color=["#c0392b" if v > 55 else "#e67e22" for v in df_cr["inad"]],
        alpha=0.88,
    )
    ax.axvline(media_geral, color="#333", linestyle="--", linewidth=1)
    for i, (_, r) in enumerate(df_cr.iterrows()):
        ax.text(r["inad"] + 0.8, i, f"{r['inad']:.1f}% (n={r['n']})", va="center", fontsize=7.5)
    ax.set_xlim(0, max(df_cr["inad"].max() + 22, 85))
    ax.set_xlabel("Taxa de inadimplência (%)")
    ax.set_title("(b) Inadimplência por Tipo de Credor")

    # Histograma de atraso dos pedidos
    vc_atr = df_comp_c["atraso"].value_counts().reindex(ORDEM_ATRASO).fillna(0)
    ax = axes[2]
    x_a = np.arange(len(LABELS_ATRASO))
    ax.bar(x_a, vc_atr.values, color="#34699a", alpha=0.88)
    for i, v in enumerate(vc_atr.values):
        ax.text(i, v + max(vc_atr.values) * 0.02, str(int(v)), ha="center", fontsize=7.5)
    ax.set_ylim(0, vc_atr.values.max() * 1.15)
    ax.set_xticks(x_a)
    ax.set_xticklabels(LABELS_ATRASO, rotation=35, ha="right")
    ax.set_xlabel("Faixa de atraso do pedido (dias)")
    ax.set_ylabel("Número de pedidos")
    ax.set_title("(c) Distribuição de Atrasos (Pedidos)")

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig_univariada_serasa_pedidos.png"), bbox_inches="tight")
    plt.close()

    # =========================================================================
    # 4. SEÇÃO II.A.4 — MATRIZES DE CORRELAÇÃO CORRIGIDAS (SPEARMAN, SEM IDs!)
    # =========================================================================
    df_corr_app = pd.DataFrame({
        "Inadimplente": df_app["inadimplente"],
        "Idade CNPJ": df_app["idade_cnpj"].apply(parse_midpoint),
        "Capital Social": df_app["capital_social"].apply(lambda v: parse_midpoint(v, 20_000_000)),
        "Sócio Negat.": df_app["serasa_socio_tem_negativacao"],
        "Qtd. Credores": df_app["serasa_credores"].dropna().str.split(",").str.len().reindex(df_app.index).fillna(0),
        "Negativações": df_app["serasa_contagem_negativacoes"],
        "Protestos": df_app["serasa_contagem_protestos"],
        "Possui iFood": df_app["ifood_faixa_preco"].notnull().astype(int),
        "Aval. iFood": df_app["ifood_contagem_avaliacoes"].apply(parse_midpoint).fillna(0),
        "Possui GMaps": flag_gmaps,
        "Aval. GMaps": df_app["google_maps_contagem_avaliacoes"].apply(parse_midpoint).fillna(0),
    })

    df_comp_c["atraso_num"] = df_comp_c["atraso"].apply(parse_midpoint)
    df_comp_c["valor_num"] = df_comp_c["valor"].apply(parse_midpoint)
    df_comp_c = df_comp_c.sort_values(["id_cliente", "data_entrega", "id_pedido"])
    g = df_comp_c.groupby("id_cliente")
    df_comp_agg = pd.DataFrame({
        "Qtd. Pedidos": g["id_pedido"].count(),
        "Valor Total": g["valor_num"].sum(),
        "Valor Médio": g["valor_num"].mean(),
        "Atraso Médio": g["atraso_num"].mean(),
        "Atraso Máx.": g["atraso_num"].max(),
        "Último Atraso": g["atraso_num"].last(),
        "% Atrasados": g["atraso_num"].apply(lambda s: (s > 0).mean()),
        "Janela (dias)": (g["data_entrega"].max() - g["data_entrega"].min()).dt.days,
    }).reset_index()
    df_comp_agg = (
        df_app[["id_cliente", "inadimplente"]]
        .merge(df_comp_agg, on="id_cliente", how="inner")
        .drop(columns=["id_cliente"])
        .rename(columns={"inadimplente": "Inadimplente"})
    )

    corr_app = df_corr_app.corr(method="spearman")
    corr_comp = df_comp_agg.corr(method="spearman")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.5))
    sns.heatmap(
        corr_app,
        mask=np.triu(np.ones_like(corr_app, dtype=bool), k=1),
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        vmin=-0.8,
        vmax=0.8,
        square=True,
        annot_kws={"size": 7.5},
        cbar_kws={"shrink": 0.78},
        ax=ax1,
    )
    ax1.set_title("(a) Correlação de Spearman — Base de Aplicação (n=3.000)")

    sns.heatmap(
        corr_comp,
        mask=np.triu(np.ones_like(corr_comp, dtype=bool), k=1),
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        vmin=-0.8,
        vmax=0.8,
        square=True,
        annot_kws={"size": 7.5},
        cbar_kws={"shrink": 0.78},
        ax=ax2,
    )
    ax2.set_title(f"(b) Correlação de Spearman — Base Comportamental (n={len(df_comp_agg)})")

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig_correlacoes_spearman.png"), bbox_inches="tight")
    plt.close()

    log("\n" + "=" * 72)
    log("SECAO II.A.4 — CORRELACOES DE SPEARMAN COM INADIMPLENTE")
    log("=" * 72)
    log("\n[Base de Aplicacao]")
    log(corr_app["Inadimplente"].sort_values(ascending=False).round(3).to_string())
    log("\n[Base Comportamental]")
    log(corr_comp["Inadimplente"].sort_values(ascending=False).round(3).to_string())

    # =========================================================================
    # 5. SEÇÃO II.A.5 — ANÁLISE MULTIVARIADA (GRUPOS DE INTERESSE)
    # =========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3))

    # (a) Idade CNPJ x Sócio Negativado
    idade_mid = df_app["idade_cnpj"].apply(parse_midpoint)
    idade_macro = pd.cut(
        idade_mid,
        bins=[0, 365, 1095, 2400, 5000, 30000],
        labels=["<=1 ano", "1-3 anos", "3-6,5 anos", "6,5-13,7 anos", ">13,7 anos"],
    )
    p1 = (
        df_app.pivot_table(
            index=idade_macro,
            columns="serasa_socio_tem_negativacao",
            values="inadimplente",
            aggfunc="mean",
            observed=False,
        )
        * 100
    )
    p1.columns = ["Sócio Limpo (0)", "Sócio Negat. (1)"]
    sns.heatmap(p1, annot=True, fmt=".1f", cmap="YlOrRd", vmin=0, vmax=60, ax=axes[0], cbar_kws={"label": "Inadimplência (%)"})
    axes[0].set_title("(a) Idade do CNPJ × Sócio Serasa")
    axes[0].set_ylabel("Faixa de idade do CNPJ")
    axes[0].set_xlabel("")

    # (b) Natureza Jurídica x Fonte
    sub2 = df_app[
        df_app["natureza_juridica"].str.startswith(("213-5", "206-2"))
        & df_app["fonte_cliente"].isin(["Fonte 1", "Fonte 2", "Fonte 5"])
    ].copy()
    sub2["nat_short"] = np.where(
        sub2["natureza_juridica"].str.startswith("213-5"),
        "Empresário\nIndividual",
        "Sociedade\nLimitada",
    )
    p2 = sub2.pivot_table(index="nat_short", columns="fonte_cliente", values="inadimplente", aggfunc="mean") * 100
    p2 = p2[["Fonte 1", "Fonte 5", "Fonte 2"]]
    sns.heatmap(p2, annot=True, fmt=".1f", cmap="YlOrRd", vmin=0, vmax=60, ax=axes[1], cbar_kws={"label": "Inadimplência (%)"})
    axes[1].set_title("(b) Natureza Jurídica × Fonte")
    axes[1].set_ylabel("")
    axes[1].set_xlabel("Fonte de aquisição")

    # (c) Recorrentes: Último Atraso x Sócio Negativado
    atraso_ord_map = {k: i for i, k in enumerate(ORDEM_ATRASO)}
    df_comp_c["atraso_ord"] = df_comp_c["atraso"].map(atraso_ord_map)
    last_o = df_comp_c.groupby("id_cliente").last().reset_index()
    rec = df_app.merge(last_o[["id_cliente", "atraso_ord"]], on="id_cliente", how="inner")
    rec["atraso_grp"] = pd.cut(
        rec["atraso_ord"],
        bins=[-1, 0, 1, 3, 8],
        labels=["Em dia (0d)", "Leve (0-2d)", "Mod. (2-6d)", "Grave (>6d)"],
    )
    p3 = (
        rec.pivot_table(
            index="atraso_grp",
            columns="serasa_socio_tem_negativacao",
            values="inadimplente",
            aggfunc="mean",
            observed=False,
        )
        * 100
    )
    p3.columns = ["Sócio Limpo (0)", "Sócio Negat. (1)"]
    sns.heatmap(p3, annot=True, fmt=".1f", cmap="YlOrRd", vmin=0, vmax=60, ax=axes[2], cbar_kws={"label": "Inadimplência (%)"})
    axes[2].set_title("(c) Último Atraso × Sócio Serasa (Rec.)")
    axes[2].set_ylabel("Atraso do pedido mais recente")
    axes[2].set_xlabel("")

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig_multivariada_grupos.png"), bbox_inches="tight")
    plt.close()

    log("\n" + "=" * 72)
    log("SECAO II.A.5 — TABELAS MULTIVARIADAS (%)")
    log("=" * 72)
    log("\n(a) Idade CNPJ x Socio Negativado (%):\n" + p1.round(1).to_string())
    log("\n(b) Natureza Juridica x Fonte (%):\n" + p2.round(1).to_string())
    log("\n(c) Ultimo Atraso x Socio Negativado (%):\n" + p3.round(1).to_string())

    # Salva resumo em texto
    with open("relatorio_tabelas_eda.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(linhas_txt))

    print(f"\nConcluido! Figuras salvas em '{OUT_DIR}/' e tabelas em 'relatorio_tabelas_eda.txt'.")


if __name__ == "__main__":
    main()
