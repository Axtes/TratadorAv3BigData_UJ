import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.dates as mdates
from matplotlib.ticker import FuncFormatter, NullFormatter
from scipy import stats
from sklearn.metrics import roc_auc_score
from statsmodels.stats.contingency_tables import Table2x2
from statsmodels.stats.outliers_influence import variance_inflation_factor

import config as cfg
from estilo import (aplicar_estilo, br, virgula, AZUL, LARANJA, TEXTO, TEXTO2, GRADE, DIV_NEG, DIV_MID, DIV_POS)

aplicar_estilo()
R = {}  # resultados-chave para o relatório


def fl(x):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else float(x)


def rank_biserial(x, y):
    """Correlação bisserial por postos (= delta de Cliff): >0 => x tende a ser maior que y."""
    u = stats.mannwhitneyu(x, y, alternative="two-sided")
    return 2 * u.statistic / (len(x) * len(y)) - 1, u.pvalue


def cramers_v(tab):
    chi2, p, dof, _ = stats.chi2_contingency(tab)
    n = tab.values.sum()
    return chi2, p, dof, np.sqrt(chi2 / (n * (min(tab.shape) - 1)))


def kruskal(groups):
    h = stats.kruskal(*groups)
    n = sum(len(g) for g in groups)
    eps2 = h.statistic * (n + 1) / (n ** 2 - 1)
    return h.statistic, h.pvalue, eps2


def ic95_media(x):
    m, s, n = x.mean(), x.std(ddof=1), len(x)
    h = 1.96 * s / np.sqrt(n)
    return m - h, m + h


def main():
    df = pd.read_parquet(cfg.PROCESSED / "pedidos_analiticos.parquet")
    it = pd.read_parquet(cfg.PROCESSED / "itens_enriquecidos.parquet")
    df["multi_vendedor"] = (df.n_vendedores > 1).astype(int)
    av = df[df.tem_avaliacao].copy()
    av["nota_baixa"] = av.nota_baixa.astype(int)

    R["n_pedidos_entregues"] = len(df)
    R["n_com_avaliacao"] = len(av)
    R["periodo"] = [str(df.order_purchase_timestamp.min().date()), str(df.order_purchase_timestamp.max().date())]

    # ================================================== A. Estatísticas descritivas
    vars_d = ["dias_entrega", "prazo_estimado", "dias_atraso", "preco_total", "frete_total", "frete_pct",
              "peso_total_g", "n_itens", "parcelas_max", "review_score"]
    linhas = []
    for v in vars_d:
        x = df[v].dropna()
        linhas.append({"variavel": v, "n": len(x), "media": x.mean(), "desvio": x.std(), "min": x.min(),
                       "q1": x.quantile(.25), "mediana": x.median(), "q3": x.quantile(.75), "max": x.max(),
                       "assimetria": stats.skew(x)})
    desc = pd.DataFrame(linhas).round(3)
    desc.to_csv(cfg.TABLES / "05_estatisticas_descritivas.csv", index=False)

    dist = av.review_score.value_counts().sort_index()
    dist_df = pd.DataFrame({"nota": dist.index, "n": dist.values, "pct": (100 * dist.values / len(av)).round(2)})
    dist_df.to_csv(cfg.TABLES / "05b_distribuicao_notas.csv", index=False)
    R["nota_media"] = fl(av.review_score.mean())
    R["pct_nota_baixa"] = fl(100 * av.nota_baixa.mean())
    R["pct_nota5"] = fl(100 * (av.review_score == 5).mean())
    R["taxa_atraso"] = fl(100 * df.atrasado.mean())
    R["dias_entrega_media"] = fl(df.dias_entrega.mean())
    R["dias_entrega_mediana"] = fl(df.dias_entrega.median())
    R["prazo_estimado_mediana"] = fl(df.prazo_estimado.median())
    R["pct_entregue_antes_prazo"] = fl(100 * (df.dias_atraso < 0).mean())
    # avaliação criada antes da entrega (limitação)
    antes = (av.review_creation_date < av.order_delivered_customer_date.dt.normalize()).mean()
    R["pct_review_antes_entrega"] = fl(100 * antes)

    # ================================================== B. Atraso x nota
    a = av[av.atrasado == 1]
    n_ = av[av.atrasado == 0]
    rb, p_mw = rank_biserial(a.review_score, n_.review_score)
    tt = stats.ttest_ind(a.review_score, n_.review_score, equal_var=False)
    ci = tt.confidence_interval()
    tab = pd.crosstab(av.atrasado, av.nota_baixa)
    chi2, p_chi, _, v_chi = cramers_v(tab)
    t22 = Table2x2(np.array([[tab.loc[1, 1], tab.loc[1, 0]], [tab.loc[0, 1], tab.loc[0, 0]]]))
    or_, (or_lo, or_hi) = t22.oddsratio, t22.oddsratio_confint()
    rr, (rr_lo, rr_hi) = t22.riskratio, t22.riskratio_confint()
    g = []
    for nome, d in [("No prazo ou adiantado", n_), ("Atrasado", a)]:
        lo, hi = ic95_media(d.review_score)
        g.append({"grupo": nome, "n": len(d), "pct_pedidos": 100 * len(d) / len(av), "nota_media": d.review_score.mean(),
                  "ic95_inf": lo, "ic95_sup": hi, "nota_mediana": d.review_score.median(),
                  "pct_nota_baixa": 100 * d.nota_baixa.mean(), "pct_nota_5": 100 * (d.review_score == 5).mean()})
    pd.DataFrame(g).round(3).to_csv(cfg.TABLES / "06_atraso_vs_nota.csv", index=False)
    R["atraso_vs_nota"] = {
        "nota_media_atrasado": fl(a.review_score.mean()), "nota_media_no_prazo": fl(n_.review_score.mean()),
        "pct_baixa_atrasado": fl(100 * a.nota_baixa.mean()), "pct_baixa_no_prazo": fl(100 * n_.nota_baixa.mean()),
        "pct_nota5_atrasado": fl(100 * (a.review_score == 5).mean()),
        "pct_nota5_no_prazo": fl(100 * (n_.review_score == 5).mean()),
        "n_atrasado": len(a), "n_no_prazo": len(n_),
        "mannwhitney_p": fl(p_mw), "rank_biserial": fl(rb),
        "welch_diff": fl(a.review_score.mean() - n_.review_score.mean()),
        "welch_ic95": [fl(ci.low), fl(ci.high)], "welch_t": fl(tt.statistic),
        "chi2": fl(chi2), "chi2_p": fl(p_chi), "cramers_v": fl(v_chi),
        "odds_ratio": fl(or_), "or_ic95": [fl(or_lo), fl(or_hi)],
        "risk_ratio": fl(rr), "rr_ic95": [fl(rr_lo), fl(rr_hi)],
    }

    # faixas de atraso (dose-resposta)
    bins = [-np.inf, -15, -8, -1, 0, 3, 7, 14, np.inf]
    labs = ["≥15 d antes", "8–14 d antes", "1–7 d antes", "No dia", "1–3 d atraso", "4–7 d atraso",
            "8–14 d atraso", ">14 d atraso"]
    av["faixa_atraso"] = pd.cut(av.dias_atraso, bins=bins, labels=labs, right=True)
    df["faixa_atraso"] = pd.cut(df.dias_atraso, bins=bins, labels=labs, right=True)
    fa = []
    for lab in labs:
        d = av[av.faixa_atraso == lab]
        lo, hi = ic95_media(d.review_score)
        fa.append({"faixa": lab, "n": len(d), "pct_pedidos": 100 * len(d) / len(av), "nota_media": d.review_score.mean(),
                   "ic95_inf": lo, "ic95_sup": hi, "pct_nota_baixa": 100 * d.nota_baixa.mean(),
                   "pct_nota_5": 100 * (d.review_score == 5).mean(),
                   **{f"pct_nota_{k}": 100 * (d.review_score == k).mean() for k in range(1, 6)}})
    fa = pd.DataFrame(fa)
    fa.round(3).to_csv(cfg.TABLES / "07_faixas_atraso.csv", index=False)
    H, p_kw, e2 = kruskal([av[av.faixa_atraso == l].review_score for l in labs])
    rho, p_rho = stats.spearmanr(av.dias_atraso, av.review_score)
    R["faixas"] = {"kw_H": fl(H), "kw_p": fl(p_kw), "kw_eps2": fl(e2), "rho_atraso_nota": fl(rho), "rho_p": fl(p_rho)}
    R["faixas_tabela"] = fa.round(2).to_dict(orient="records")

    # --- Figura f03: distribuição da nota e do atraso
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 3.0))
    ax[0].bar(dist_df.nota, dist_df.pct, color=AZUL, width=0.65)
    for x, y in zip(dist_df.nota, dist_df.pct):
        ax[0].text(x, y + 1, f"{br(y, 1)}%", ha="center", fontsize=7.5, color=TEXTO2)
    ax[0].set_xlabel("Nota da avaliação")
    ax[0].set_ylabel("% dos pedidos avaliados")
    ax[0].set_title("Distribuição das notas", loc="left")
    ax[1].hist(df.dias_atraso.clip(-40, 40), bins=80, color=AZUL)
    ax[1].axvline(0, color=LARANJA, lw=2)
    ax[1].text(1, ax[1].get_ylim()[1] * 0.9, f"atrasados: {br(100 * df.atrasado.mean(), 1)}%", color=LARANJA, fontsize=8)
    ax[1].set_xlabel("Dias de atraso (cortado em ±40)")
    ax[1].set_ylabel("Pedidos")
    ax[1].set_title("Dias de atraso (entrega − prazo)", loc="left")
    fig.tight_layout()
    fig.savefig(cfg.FIGS / "f03_distribuicoes_nota_atraso.png")
    plt.close(fig)

    # --- Figura f04: nota por faixa de atraso
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.8))
    cores = [AZUL] * 4 + [LARANJA] * 4
    ax[0].bar(range(len(labs)), fa.pct_nota_baixa, color=cores, width=0.7)
    for i, v in enumerate(fa.pct_nota_baixa):
        ax[0].text(i, v + 1, f"{v:.0f}%", ha="center", fontsize=7, color=TEXTO2)
    ax[0].set_xticks(range(len(labs)), labs, rotation=35, ha="right")
    ax[0].set_ylabel("% de notas baixas (1–2)")
    ax[0].set_title("Notas baixas (1–2) por faixa", loc="left")
    cn = ["#ec4647", "#f9a58c", "#c9c9c9", "#6aabf1", "#1b64be"]
    bottom = np.zeros(len(labs))
    for k, c in zip(range(1, 6), cn):
        v = fa[f"pct_nota_{k}"].values
        ax[1].bar(range(len(labs)), v, bottom=bottom, color=c, width=0.7, edgecolor="white", linewidth=1.2, label=f"Nota {k}")
        bottom += v
    ax[1].set_xticks(range(len(labs)), labs, rotation=35, ha="right")
    ax[1].set_ylabel("% dos pedidos avaliados")
    ax[1].set_title("Composição das notas por faixa", loc="left")
    ax[1].legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.36), fontsize=7.5)
    ax[1].set_ylim(0, 100)
    fig.tight_layout()
    fig.savefig(cfg.FIGS / "f04_nota_por_faixa_atraso.png")
    plt.close(fig)

    # ================================================== C. Correlações (Spearman)
    nomes = {"review_score": "Nota", "dias_entrega": "Dias p/ entrega", "dias_atraso": "Dias de atraso",
             "prazo_estimado": "Prazo estimado", "frete_pct": "Frete/preço", "preco_total": "Preço total",
             "peso_total_g": "Peso total", "n_itens": "Nº de itens", "parcelas_max": "Parcelas",
             "todos_mesmo_estado": "Mesmo estado"}
    cols = list(nomes)
    corr = av[cols].corr(method="spearman")
    corr.rename(index=nomes, columns=nomes).round(3).to_csv(cfg.TABLES / "08_matriz_spearman.csv")
    lin = []
    for v in cols[1:]:
        s = av[["review_score", v]].dropna()
        r_, p_ = stats.spearmanr(s.review_score, s[v])
        lin.append({"variavel": nomes[v], "rho_spearman_com_nota": r_, "p_valor": p_, "n": len(s)})
    pd.DataFrame(lin).round(4).to_csv(cfg.TABLES / "08b_correlacao_com_nota.csv", index=False)
    R["spearman_nota"] = {r["variavel"]: fl(r["rho_spearman_com_nota"]) for r in lin}
    cmap = LinearSegmentedColormap.from_list("div", [DIV_NEG, DIV_MID, DIV_POS])
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    im = ax.imshow(corr.values, cmap=cmap, vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)), [nomes[c] for c in cols], rotation=40, ha="right")
    ax.set_yticks(range(len(cols)), [nomes[c] for c in cols])
    ax.grid(False)
    for i in range(len(cols)):
        for j in range(len(cols)):
            ax.text(j, i, br(corr.values[i, j], 2), ha="center", va="center", fontsize=6.8,
                    color="white" if abs(corr.values[i, j]) > 0.6 else TEXTO)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("ρ de Spearman")
    virgula(cb.ax, y=True)
    ax.set_title("Correlação de Spearman (ρ)", loc="left")
    fig.tight_layout()
    fig.savefig(cfg.FIGS / "f05_correlacao_spearman.png")
    plt.close(fig)

    # ================================================== D. Frete
    av["quintil_frete"] = pd.qcut(av.frete_pct, 5, labels=["Q1 (menor)", "Q2", "Q3", "Q4", "Q5 (maior)"])
    df["quintil_frete"] = pd.qcut(df.frete_pct, 5, labels=["Q1 (menor)", "Q2", "Q3", "Q4", "Q5 (maior)"])
    qf = av.groupby("quintil_frete", observed=True).agg(
        n=("order_id", "size"), frete_pct_mediana=("frete_pct", "median"), nota_media=("review_score", "mean"),
        pct_nota_baixa=("nota_baixa", lambda s: 100 * s.mean()), taxa_atraso=("atrasado", lambda s: 100 * s.mean()),
        dias_entrega_mediana=("dias_entrega", "median")).reset_index()
    qf.round(3).to_csv(cfg.TABLES / "09_frete_quintis.csv", index=False)
    Hq, pq, eq = kruskal([av[av.quintil_frete == q].review_score for q in qf.quintil_frete])
    rho_f, p_f = stats.spearmanr(av.frete_pct, av.review_score)
    ok = av[av.atrasado == 0]
    rho_f0, p_f0 = stats.spearmanr(ok.frete_pct, ok.review_score)
    R["frete"] = {"kw_H": fl(Hq), "kw_p": fl(pq), "kw_eps2": fl(eq), "rho": fl(rho_f), "rho_p": fl(p_f),
                  "rho_no_prazo": fl(rho_f0), "rho_no_prazo_p": fl(p_f0),
                  "tabela": qf.round(2).to_dict(orient="records")}

    # ================================================== E. Geografia
    uf = df.groupby("customer_state").agg(
        pedidos=("order_id", "size"), taxa_atraso=("atrasado", lambda s: 100 * s.mean()),
        dias_entrega_media=("dias_entrega", "mean"), dias_entrega_mediana=("dias_entrega", "median"),
        nota_media=("review_score", "mean"), frete_pct_mediano=("frete_pct", "median")).reset_index()
    uf.round(3).sort_values("taxa_atraso", ascending=False).to_csv(cfg.TABLES / "10_por_uf.csv", index=False)
    rg = df.groupby("regiao").agg(
        pedidos=("order_id", "size"), taxa_atraso=("atrasado", lambda s: 100 * s.mean()),
        dias_entrega_mediana=("dias_entrega", "median"), nota_media=("review_score", "mean"),
        pct_mesmo_estado=("todos_mesmo_estado", lambda s: 100 * s.mean())).reset_index()
    rg.round(3).sort_values("taxa_atraso", ascending=False).to_csv(cfg.TABLES / "11_por_regiao.csv", index=False)
    chi_r, p_r, dof_r, v_r = cramers_v(pd.crosstab(df.regiao, df.atrasado))
    Hr, pr_, er = kruskal([g.dias_entrega.values for _, g in df.groupby("regiao")])
    R["regiao"] = {"chi2": fl(chi_r), "p": fl(p_r), "dof": int(dof_r), "cramers_v": fl(v_r),
                   "kw_H": fl(Hr), "kw_p": fl(pr_), "kw_eps2": fl(er), "tabela": rg.round(2).to_dict(orient="records")}
    uf_sig = uf[uf.pedidos >= 300].sort_values("taxa_atraso")
    R["uf_pior_atraso"] = uf_sig.sort_values("taxa_atraso", ascending=False).head(5).round(2).to_dict(orient="records")
    R["uf_melhor_atraso"] = uf_sig.head(3).round(2).to_dict(orient="records")
    R["uf_maior_prazo"] = uf_sig.sort_values("dias_entrega_mediana", ascending=False).head(3).round(2).to_dict(orient="records")

    fig, ax = plt.subplots(figsize=(5.8, 0.24 * len(uf_sig) + 1.3))
    ax.barh(uf_sig.customer_state, uf_sig.taxa_atraso, color=AZUL, height=0.65)
    media_nac = 100 * df.atrasado.mean()
    ax.axvline(media_nac, color=LARANJA, lw=1.6, ls="--")
    ax.text(media_nac + 0.2, -0.9, f"média nacional {br(media_nac, 1)}%", color=LARANJA, fontsize=7.5)
    for y, v in enumerate(uf_sig.taxa_atraso):
        ax.text(v + 0.2, y, f"{br(v, 1)}%", va="center", fontsize=7, color=TEXTO2)
    ax.set_xlabel("% de pedidos entregues com atraso")
    ax.set_title("Taxa de atraso por UF (UFs com ≥ 300 pedidos)", loc="left")
    virgula(ax, x=True)
    fig.tight_layout()
    fig.savefig(cfg.FIGS / "f06_atraso_por_uf.png")
    plt.close(fig)

    # mesmo estado
    se = df.groupby("todos_mesmo_estado").agg(
        pedidos=("order_id", "size"), dias_entrega_mediana=("dias_entrega", "median"),
        dias_entrega_media=("dias_entrega", "mean"), taxa_atraso=("atrasado", lambda s: 100 * s.mean()),
        nota_media=("review_score", "mean"), frete_pct_mediano=("frete_pct", "median")).reset_index()
    se.round(3).to_csv(cfg.TABLES / "12_mesmo_estado.csv", index=False)
    m1, m0 = df[df.todos_mesmo_estado == 1], df[df.todos_mesmo_estado == 0]
    rb_e, p_e = rank_biserial(m1.dias_entrega, m0.dias_entrega)
    chi_e, p_ce, _, v_e = cramers_v(pd.crosstab(df.todos_mesmo_estado, df.atrasado))
    rb_n, p_n = rank_biserial(m1.review_score.dropna(), m0.review_score.dropna())
    R["mesmo_estado"] = {"pct_pedidos_mesmo_estado": fl(100 * df.todos_mesmo_estado.mean()),
                         "mediana_dias_mesmo": fl(m1.dias_entrega.median()), "mediana_dias_outro": fl(m0.dias_entrega.median()),
                         "taxa_atraso_mesmo": fl(100 * m1.atrasado.mean()), "taxa_atraso_outro": fl(100 * m0.atrasado.mean()),
                         "nota_media_mesmo": fl(m1.review_score.mean()), "nota_media_outro": fl(m0.review_score.mean()),
                         "rb_dias": fl(rb_e), "p_dias": fl(p_e), "chi2_atraso": fl(chi_e), "p_atraso": fl(p_ce),
                         "cramers_v_atraso": fl(v_e), "rb_nota": fl(rb_n), "p_nota": fl(p_n)}
    pct_sp = 100 * (df.uf_vendedor == "SP").mean()
    R["pct_vendedor_sp"] = fl(pct_sp)

    fig, ax = plt.subplots(figsize=(4.2, 3.5))
    bp = ax.boxplot([m1.dias_entrega, m0.dias_entrega], tick_labels=["Vendedor e cliente\nna mesma UF", "UFs diferentes"],
                    showfliers=False, patch_artist=True, widths=0.5, medianprops=dict(color=TEXTO, lw=1.8))
    for patch, c in zip(bp["boxes"], [AZUL, LARANJA]):
        patch.set_facecolor(c)
        patch.set_alpha(0.85)
        patch.set_edgecolor("white")
    ax.set_ylabel("Dias entre compra e entrega")
    ax.set_title("Prazo: mesma UF × UFs diferentes", loc="left")
    fig.tight_layout()
    fig.savefig(cfg.FIGS / "f07_prazo_mesmo_estado.png")
    plt.close(fig)

    # ================================================== F. Série temporal
    mm = df.groupby("mes_compra").agg(
        pedidos=("order_id", "size"), taxa_atraso=("atrasado", lambda s: 100 * s.mean()),
        nota_media=("review_score", "mean"), dias_entrega_media=("dias_entrega", "mean"),
        pct_nota_baixa=("nota_baixa", lambda s: 100 * s.mean())).reset_index()
    mm.round({c: 3 for c in mm.columns if c != "mes_compra"}).to_csv(cfg.TABLES / "13_serie_mensal.csv", index=False)
    mmf = mm[mm.pedidos >= 300].copy()
    r_m, p_m = stats.spearmanr(mmf.taxa_atraso, mmf.nota_media)
    pr_m, pp_m = stats.pearsonr(mmf.taxa_atraso, mmf.nota_media)
    i_max = mmf.taxa_atraso.idxmax()
    R["mensal"] = {"n_meses": len(mmf), "spearman": fl(r_m), "spearman_p": fl(p_m), "pearson": fl(pr_m), "pearson_p": fl(pp_m),
                   "mes_pior_atraso": str(mmf.loc[i_max, "mes_compra"].date()), "pior_taxa": fl(mmf.loc[i_max, "taxa_atraso"]),
                   "nota_no_pior_mes": fl(mmf.loc[i_max, "nota_media"]),
                   "mes_inicio": str(mmf.mes_compra.min().date()), "mes_fim": str(mmf.mes_compra.max().date())}
    fig, ax = plt.subplots(2, 1, figsize=(6.8, 4.6), sharex=True)
    ax[0].plot(mmf.mes_compra, mmf.taxa_atraso, color=LARANJA, marker="o", ms=4)
    ax[0].set_ylabel("% de pedidos atrasados")
    ax[0].set_title("Taxa de atraso por mês de compra", loc="left")
    ax[1].plot(mmf.mes_compra, mmf.nota_media, color=AZUL, marker="o", ms=4)
    ax[1].set_ylabel("Nota média")
    ax[1].set_title("Nota média por mês de compra", loc="left")
    ax[0].annotate("Black Friday\n(nov/2017)", (pd.Timestamp("2017-11-01"), mmf.set_index("mes_compra").taxa_atraso.get(pd.Timestamp("2017-11-01"), np.nan)),
                   xytext=(12, 12), textcoords="offset points", fontsize=7.5, color=TEXTO2, arrowprops=dict(arrowstyle="-", color=TEXTO2))
    virgula(ax[0], y=True)
    virgula(ax[1], y=True)
    ax[1].xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax[1].xaxis.set_major_formatter(mdates.DateFormatter("%m/%Y"))
    fig.tight_layout()
    fig.savefig(cfg.FIGS / "f08_serie_mensal.png")
    plt.close(fig)

    # ================================================== G. Onde nasce o atraso (etapas)
    et = []
    nomes_et = {"horas_aprovacao": "Aprovação do pagamento (horas)", "dias_aprov_postagem": "Aprovação → postagem (dias)",
                "dias_postagem_entrega": "Postagem → entrega ao cliente (dias)", "prazo_estimado": "Prazo prometido (dias)"}
    for v, nm in nomes_et.items():
        x1 = df.loc[df.atrasado == 1, v].dropna()
        x0 = df.loc[df.atrasado == 0, v].dropna()
        rb_, p_ = rank_biserial(x1, x0)
        et.append({"etapa": nm, "mediana_no_prazo": x0.median(), "mediana_atrasados": x1.median(),
                   "razao_medianas": x1.median() / x0.median() if x0.median() else np.nan,
                   "rank_biserial": rb_, "p_valor": p_, "n_no_prazo": len(x0), "n_atrasados": len(x1)})
    pd.DataFrame(et).round(4).to_csv(cfg.TABLES / "14_etapas_do_atraso.csv", index=False)
    R["etapas"] = pd.DataFrame(et).round(3).to_dict(orient="records")

    # ================================================== H. Regressão logística: nota baixa
    pred = ["atrasado", "frete_pct_z", "preco_total_z", "peso_total_g_z", "prazo_estimado_z",
            "n_itens_z", "parcelas_max_z", "todos_mesmo_estado", "multi_vendedor"]
    termos = " + ".join(pred) + " + C(regiao, Treatment('Sudeste'))"
    m = av.dropna(subset=pred + ["regiao"]).copy()
    modelo = smf.logit(f"nota_baixa ~ {termos}", data=m).fit(disp=0)
    res = pd.DataFrame({"termo": modelo.params.index, "coef": modelo.params.values,
                        "odds_ratio": np.exp(modelo.params.values),
                        "or_ic95_inf": np.exp(modelo.conf_int()[0].values), "or_ic95_sup": np.exp(modelo.conf_int()[1].values),
                        "p_valor": modelo.pvalues.values})
    bonito = {"Intercept": "Intercepto", "atrasado": "Pedido atrasado (sim vs não)",
              "dias_atraso_pos_z": "Severidade do atraso (+1 DP de log dias)", "frete_pct_z": "Frete/preço (+1 DP de log)",
              "preco_total_z": "Preço total (+1 DP de log)", "peso_total_g_z": "Peso total (+1 DP de log)",
              "prazo_estimado_z": "Prazo estimado (+1 DP)", "n_itens_z": "Nº de itens (+1 DP de log)",
              "parcelas_max_z": "Parcelas (+1 DP de log)", "todos_mesmo_estado": "Vendedor na mesma UF",
              "multi_vendedor": "Mais de um vendedor"}
    res["rotulo"] = res.termo.map(bonito).fillna(res.termo.str.replace(r"C\(regiao.*\)\[T\.(.*)\]", r"Região \1 (vs Sudeste)", regex=True))
    res.round(4).to_csv(cfg.TABLES / "15_regressao_logistica_nota_baixa.csv", index=False)
    X = modelo.model.exog
    vif = pd.DataFrame({"termo": modelo.model.exog_names,
                        "vif": [variance_inflation_factor(X, i) for i in range(X.shape[1])]}).query("termo != 'Intercept'")
    vif.round(2).to_csv(cfg.TABLES / "15b_vif.csv", index=False)
    auc = roc_auc_score(m.nota_baixa, modelo.predict(m))
    R["logit_nota"] = {"n": int(modelo.nobs), "pseudo_r2": fl(modelo.prsquared), "llr_p": fl(modelo.llr_pvalue),
                       "auc": fl(auc), "vif_max": fl(vif.vif.max()),
                       "coefs": res.round(4).drop(columns=["coef"]).to_dict(orient="records")}
    print(res[["rotulo", "odds_ratio", "or_ic95_inf", "or_ic95_sup", "p_valor"]].round(3).to_string(index=False))
    print("pseudoR2", modelo.prsquared, "AUC", auc, "VIF max", vif.vif.max())

    # modelo estendido: acrescenta a severidade do atraso (dias, em log, padronizados)
    ext = smf.logit(f"nota_baixa ~ {termos} + dias_atraso_pos_z", data=m).fit(disp=0)
    ci_ext = np.exp(ext.conf_int())
    R["logit_nota_severidade"] = {
        "or_atrasado": fl(np.exp(ext.params["atrasado"])),
        "or_atrasado_ic95": [fl(ci_ext.loc["atrasado", 0]), fl(ci_ext.loc["atrasado", 1])],
        "or_severidade": fl(np.exp(ext.params["dias_atraso_pos_z"])),
        "or_severidade_ic95": [fl(ci_ext.loc["dias_atraso_pos_z", 0]), fl(ci_ext.loc["dias_atraso_pos_z", 1])],
        "pseudo_r2": fl(ext.prsquared),
        "auc": fl(roc_auc_score(m.nota_baixa, ext.predict(m)))}
    pd.DataFrame({"termo": ext.params.index, "odds_ratio": np.exp(ext.params.values),
                  "or_ic95_inf": ci_ext[0].values, "or_ic95_sup": ci_ext[1].values,
                  "p_valor": ext.pvalues.values}).round(4).to_csv(
        cfg.TABLES / "15c_regressao_logistica_nota_baixa_com_severidade.csv", index=False)

    # forest plot
    f = res[res.termo != "Intercept"].iloc[::-1].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(7.0, 0.30 * len(f) + 1.4))
    cores_f = [LARANJA if o > 1 else AZUL for o in f.odds_ratio]
    ax.hlines(range(len(f)), f.or_ic95_inf, f.or_ic95_sup, color=cores_f, lw=2)
    ax.scatter(f.odds_ratio, range(len(f)), color=cores_f, s=36, zorder=3, edgecolor="white", linewidth=1)
    ax.axvline(1, color=TEXTO2, lw=1, ls="--")
    ax.set_xscale("log")
    ax.set_xlim(0.6, 32)
    ax.set_xticks([0.7, 1, 2, 4, 8, 16])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, p: f"{v:g}".replace(".", ",")))
    ax.xaxis.set_minor_formatter(NullFormatter())
    for y_, (o_, hi_) in enumerate(zip(f.odds_ratio, f.or_ic95_sup)):
        ax.text(max(hi_, o_) * 1.08, y_, br(o_, 2), va="center", fontsize=7.5, color=TEXTO2)
    ax.set_yticks(range(len(f)), f.rotulo)
    ax.set_xlabel("Odds ratio (escala log) e IC 95%; referência = 1.  Laranja: aumenta a chance; azul: reduz.")
    ax.set_title("Fatores associados à nota baixa (1–2): regressão logística", loc="left")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(cfg.FIGS / "f09_forest_odds_nota_baixa.png")
    plt.close(fig)

    # ================================================== I. Regressão logística: atraso
    pred2 = ["todos_mesmo_estado", "peso_total_g_z", "frete_pct_z", "preco_total_z", "prazo_estimado_z", "n_itens_z",
             "multi_vendedor"]
    m2 = df.dropna(subset=pred2 + ["regiao"]).copy()
    mod2 = smf.logit("atrasado ~ " + " + ".join(pred2) + " + C(regiao, Treatment('Sudeste'))", data=m2).fit(disp=0)
    res2 = pd.DataFrame({"termo": mod2.params.index, "odds_ratio": np.exp(mod2.params.values),
                         "or_ic95_inf": np.exp(mod2.conf_int()[0].values), "or_ic95_sup": np.exp(mod2.conf_int()[1].values),
                         "p_valor": mod2.pvalues.values})
    bonito2 = {**bonito, "frete_pct_z": "Frete/preço (+1 DP de log)", "todos_mesmo_estado": "Vendedor na mesma UF"}
    res2["rotulo"] = res2.termo.map(bonito2).fillna(res2.termo.str.replace(r"C\(regiao.*\)\[T\.(.*)\]", r"Região \1 (vs Sudeste)", regex=True))
    res2.round(4).to_csv(cfg.TABLES / "16_regressao_logistica_atraso.csv", index=False)
    auc2 = roc_auc_score(m2.atrasado, mod2.predict(m2))
    R["logit_atraso"] = {"n": int(mod2.nobs), "pseudo_r2": fl(mod2.prsquared), "auc": fl(auc2),
                         "coefs": res2.round(4).to_dict(orient="records")}
    print(res2[["rotulo", "odds_ratio", "or_ic95_inf", "or_ic95_sup", "p_valor"]].round(3).to_string(index=False))

    # ================================================== J. Sensibilidade do efeito "atrasado"
    def or_atraso(dados):
        """Refaz o modelo principal (mesmas covariáveis) em outro recorte/definição de desfecho."""
        ps = [c for c in pred if dados[c].nunique() > 1]          # remove covariável constante no recorte
        mod = smf.logit("nota_baixa ~ " + " + ".join(ps) + " + C(regiao, Treatment('Sudeste'))", data=dados).fit(disp=0)
        lo, hi = np.exp(mod.conf_int().loc["atrasado"])
        return np.exp(mod.params["atrasado"]), lo, hi, int(mod.nobs)

    sens = []
    base = m.copy()
    cen = {"Modelo base (nota ≤ 2)": base,
           "Desfecho mais severo (nota = 1)": base.assign(nota_baixa=(base.review_score == 1).astype(int)),
           "Desfecho mais amplo (nota ≤ 3)": base.assign(nota_baixa=(base.review_score <= 3).astype(int)),
           "Só pedidos de 1 vendedor": base[base.multi_vendedor == 0],
           "Sem cronologia inconsistente": base[~base.flag_cronologia],
           "Sem outliers extremos de preço/frete/peso/prazo": base[~(base.out_preco_total | base.out_frete_total | base.out_peso_total_g | base.out_dias_entrega)],
           "Só 2018 (jan–ago)": base[(base.order_purchase_timestamp >= "2018-01-01")]}
    for nome, d in cen.items():
        o_, lo, hi, n = or_atraso(d)
        sens.append({"cenario": nome, "n": n, "odds_ratio_atrasado": o_, "ic95_inf": lo, "ic95_sup": hi})
    sens = pd.DataFrame(sens)
    sens.round(3).to_csv(cfg.TABLES / "17_sensibilidade_atraso.csv", index=False)
    R["sensibilidade"] = sens.round(3).to_dict(orient="records")
    print(sens.round(2).to_string(index=False))

    # ================================================== K. Categorias (descritivo)
    cat = df.groupby("categoria_principal").agg(
        pedidos=("order_id", "size"), taxa_atraso=("atrasado", lambda s: 100 * s.mean()),
        nota_media=("review_score", "mean"), pct_nota_baixa=("nota_baixa", lambda s: 100 * s.mean()),
        dias_entrega_mediana=("dias_entrega", "median"), peso_mediano_g=("peso_total_g", "median")).reset_index()
    cat = cat[cat.pedidos >= 1000].sort_values("pedidos", ascending=False)
    cat.round(3).to_csv(cfg.TABLES / "18_categorias_principais.csv", index=False)
    R["n_categorias_1000"] = len(cat)

    # ================================================== L. Volume processado
    R["volume"] = {"registros_brutos": int(sum(pd.read_csv(cfg.TABLES / "00_inventario_arquivos.csv").registros)),
                   "itens_processados": len(it), "pedidos_analiticos": len(df)}

    with open(cfg.ROOT / "outputs" / "resultados_chave.json", "w", encoding="utf-8") as fh:
        json.dump(R, fh, ensure_ascii=False, indent=2, default=lambda o: float(o) if isinstance(o, (np.floating, np.integer)) else str(o))
    print("\nOK: resultados_chave.json gravado")


if __name__ == "__main__":
    main()
