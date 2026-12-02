import re
import unicodedata

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator
from scipy import stats

import config as C
from estilo import aplicar_estilo, br, virgula, AZUL, LARANJA, TEXTO2

aplicar_estilo()

REGIAO = {
    **dict.fromkeys(["AC", "AP", "AM", "PA", "RO", "RR", "TO"], "Norte"),
    **dict.fromkeys(["AL", "BA", "CE", "MA", "PB", "PE", "PI", "RN", "SE"], "Nordeste"),
    **dict.fromkeys(["DF", "GO", "MT", "MS"], "Centro-Oeste"),
    **dict.fromkeys(["ES", "MG", "RJ", "SP"], "Sudeste"),
    **dict.fromkeys(["PR", "RS", "SC"], "Sul"),
}
TRADUCAO_MANUAL = {
    "pc_gamer": "pc_gamer",
    "portateis_cozinha_e_preparadores_de_alimentos": "portable_kitchen_food_preparers",
}
LOG = []


def log(etapa, descricao, antes, depois):
    LOG.append({"etapa": etapa, "descricao": descricao, "registros_antes": int(antes),
                "registros_depois": int(depois), "afetados": int(abs(antes - depois))})
    print(f"[{etapa}] {descricao}: {antes:,} -> {depois:,}")


def sem_acento(s):
    return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()


def limpar_cidade(s):
    if pd.isna(s):
        return np.nan
    s = sem_acento(str(s).lower().strip())
    s = re.split(r"\s*[/\\,]\s*|\s+-\s+", s)[0]       # remove "/ UF", ", estado", etc.
    s = re.sub(r"\(.*?\)", "", s).strip()
    s = s.replace("´", "'")
    if re.fullmatch(r"[\d\s\-]*", s) or "@" in s or s == "":
        return np.nan                                  # CEP/e-mail no lugar do nome
    return s


def iqr_flags(x, k):
    q1, q3 = x.quantile([0.25, 0.75])
    i = q3 - q1
    return (x < q1 - k * i) | (x > q3 + k * i)


def main():
    I = C.INTERIM
    o = pd.read_parquet(I / "orders.parquet")
    it = pd.read_parquet(I / "order_items.parquet")
    pg = pd.read_parquet(I / "order_payments.parquet")
    rv = pd.read_parquet(I / "order_reviews.parquet")
    cu = pd.read_parquet(I / "customers.parquet")
    pr = pd.read_parquet(I / "products.parquet")
    se = pd.read_parquet(I / "sellers.parquet")
    tr = pd.read_parquet(I / "category_translation.parquet")

    # ------------------------------------------------------------------ produtos
    pr = pr.rename(columns={"product_name_lenght": "product_name_length",
                            "product_description_lenght": "product_description_length"})
    trad = dict(zip(tr.product_category_name, tr.product_category_name_english)) | TRADUCAO_MANUAL
    pr["categoria"] = pr.product_category_name.map(trad)
    n_sem_cat = pr.product_category_name.isna().sum()
    pr["categoria"] = pr["categoria"].fillna("sem_categoria")
    log("P22/P23", "Produtos com categoria ausente -> 'sem_categoria'; 2 categorias traduzidas manualmente",
        len(pr), len(pr))

    dims = ["product_weight_g", "product_length_cm", "product_height_cm", "product_width_cm"]
    pr.loc[pr.product_weight_g == 0, "product_weight_g"] = np.nan          # peso 0 g = inválido
    pr["peso_imputado"] = pr[dims].isna().any(axis=1)
    for c in dims:
        med_cat = pr.groupby("categoria")[c].transform("median")
        pr[c] = pr[c].fillna(med_cat).fillna(pr[c].median())
    pr["volume_cm3"] = pr.product_length_cm * pr.product_height_cm * pr.product_width_cm
    log("P24/P25", "Peso/dimensões ausentes ou 0 g imputados pela mediana da categoria",
        int(pr.peso_imputado.sum()), 0)

    # ----------------------------------------------------------------- vendedores
    cidades_antes = se.seller_city.nunique()
    se["seller_city"] = se.seller_city.map(limpar_cidade)
    log("P27", f"Cidades de vendedores normalizadas (únicas {cidades_antes} -> {se.seller_city.nunique()}; "
               f"{se.seller_city.isna().sum()} viraram NaN por serem CEP/lixo)",
        cidades_antes, se.seller_city.nunique())

    # ---------------------------------------------------------------- clientes
    cu["customer_city"] = cu.customer_city.map(limpar_cidade)
    cu["regiao"] = cu.customer_state.map(REGIAO)

    # ------------------------------------------------------------------ pedidos
    n0 = len(o)
    o = o[o.order_status == "delivered"].copy()
    log("E1", "Manter apenas pedidos com status 'delivered' (demais não têm desfecho de entrega)", n0, len(o))
    n1 = len(o)
    o = o[o.order_delivered_customer_date.notna()].copy()
    log("E2", "Remover entregues sem data de entrega ao cliente (P04)", n1, len(o))

    # cronologia
    o["flag_postagem_antes_aprovacao"] = o.order_delivered_carrier_date < o.order_approved_at
    o["flag_entrega_antes_postagem"] = o.order_delivered_customer_date < o.order_delivered_carrier_date
    o["flag_cronologia"] = o.flag_postagem_antes_aprovacao | o.flag_entrega_antes_postagem
    log("E3", "Pedidos com cronologia inconsistente SINALIZADOS (mantidos; durações derivadas ficam NaN)",
        len(o), len(o))
    print("   flag_cronologia:", int(o.flag_cronologia.sum()))

    dia = 86400
    o["dias_entrega"] = (o.order_delivered_customer_date - o.order_purchase_timestamp).dt.total_seconds() / dia
    o["prazo_estimado"] = (o.order_estimated_delivery_date - o.order_purchase_timestamp).dt.total_seconds() / dia
    o["dias_atraso"] = (o.order_delivered_customer_date.dt.normalize()
                        - o.order_estimated_delivery_date.dt.normalize()).dt.days  # >0 = atrasou
    o["atrasado"] = (o.dias_atraso > 0).astype(int)
    o["dias_atraso_pos"] = o.dias_atraso.clip(lower=0)
    o["horas_aprovacao"] = (o.order_approved_at - o.order_purchase_timestamp).dt.total_seconds() / 3600
    ok_post = ~o.flag_postagem_antes_aprovacao
    o["dias_aprov_postagem"] = ((o.order_delivered_carrier_date - o.order_approved_at)
                                .dt.total_seconds() / dia).where(ok_post)
    ok_ent = ~o.flag_entrega_antes_postagem
    o["dias_postagem_entrega"] = ((o.order_delivered_customer_date - o.order_delivered_carrier_date)
                                  .dt.total_seconds() / dia).where(ok_ent)
    o["mes_compra"] = o.order_purchase_timestamp.dt.to_period("M").dt.to_timestamp()

    # --------------------------------------------------------------------- itens
    it = it.merge(pr[["product_id", "categoria", "product_weight_g", "volume_cm3",
                      "product_photos_qty"]], on="product_id", how="left")
    it = it.merge(se[["seller_id", "seller_state", "seller_city"]], on="seller_id", how="left")
    it = it.merge(o[["order_id", "customer_id"]], on="order_id", how="left")
    it = it.merge(cu[["customer_id", "customer_state"]], on="customer_id", how="left")
    it["mesmo_estado"] = it.seller_state == it.customer_state
    it["frete_pct_item"] = it.freight_value / it.price
    it["out_preco"] = iqr_flags(it.price, 1.5)
    it["out_frete"] = iqr_flags(it.freight_value, 1.5)
    it["out_preco_extremo"] = iqr_flags(it.price, 3)
    it["out_frete_extremo"] = iqr_flags(it.freight_value, 3)
    it.to_parquet(C.PROCESSED / "itens_enriquecidos.parquet", index=False)
    log("E4", "Tabela de itens enriquecida (produto, vendedor, cliente) e outliers sinalizados",
        len(it), len(it))

    it_ent = it[it.order_id.isin(o.order_id)]
    agg = it_ent.groupby("order_id").agg(
        n_itens=("order_item_id", "size"),
        n_produtos=("product_id", "nunique"),
        n_vendedores=("seller_id", "nunique"),
        preco_total=("price", "sum"),
        frete_total=("freight_value", "sum"),
        peso_total_g=("product_weight_g", "sum"),
        volume_total_cm3=("volume_cm3", "sum"),
        prop_mesmo_estado=("mesmo_estado", "mean"),
    ).reset_index()
    agg["todos_mesmo_estado"] = (agg.prop_mesmo_estado == 1).astype(int)
    agg["frete_pct"] = agg.frete_total / agg.preco_total
    cat = (it_ent.sort_values(["order_id", "price"], ascending=[True, False])
           .drop_duplicates("order_id")[["order_id", "categoria", "seller_state"]]
           .rename(columns={"categoria": "categoria_principal", "seller_state": "uf_vendedor"}))
    n2 = len(o)
    o = o.merge(agg, on="order_id", how="inner").merge(cat, on="order_id", how="left")
    log("E5", "Itens agregados por pedido (pedidos entregues sem item seriam descartados)", n2, len(o))

    # ----------------------------------------------------------------- clientes
    o = o.merge(cu[["customer_id", "customer_unique_id", "customer_city", "customer_state", "regiao"]],
                on="customer_id", how="left")

    # ---------------------------------------------------------------- pagamentos
    pg = pg.copy()
    pg["payment_installments"] = pg.payment_installments.clip(lower=1)
    pg_ag = pg.groupby("order_id").agg(
        pagamento_total=("payment_value", "sum"),
        parcelas_max=("payment_installments", "max"),
        n_formas_pagto=("payment_type", "nunique"),
    ).reset_index()
    tipo = (pg.sort_values(["order_id", "payment_value"], ascending=[True, False])
            .drop_duplicates("order_id")[["order_id", "payment_type"]]
            .rename(columns={"payment_type": "tipo_pagamento"}))
    o = o.merge(pg_ag, on="order_id", how="left").merge(tipo, on="order_id", how="left")
    log("E6", "Pagamentos agregados por pedido (parcelas 0 -> 1); pedidos sem pagamento ficam NaN",
        len(o), len(o))

    # --------------------------------------------------------------- avaliações
    n_rev = len(rv)
    rv = rv[rv.review_score.between(1, 5)]
    rv = (rv.sort_values(["order_id", "review_answer_timestamp"])
          .drop_duplicates("order_id", keep="last")[["order_id", "review_score", "review_creation_date"]])
    log("E7", "Avaliações deduplicadas por pedido (mantida a mais recente)", n_rev, len(rv))
    n3 = len(o)
    o = o.merge(rv, on="order_id", how="left")
    o["tem_avaliacao"] = o.review_score.notna()
    o["nota_baixa"] = np.where(o.review_score.isna(), np.nan, (o.review_score <= 2).astype(float))
    log("E8", f"Pedidos entregues SEM avaliação ({int((~o.tem_avaliacao).sum())}) mantidos para a análise "
              "logística; excluídos só das análises de nota", n3, len(o))

    # --------------------------------------------------- outliers e winsorização
    for v in ["preco_total", "frete_total", "peso_total_g", "dias_entrega", "frete_pct"]:
        o[f"out_{v}"] = iqr_flags(o[v], 3)               # extremos (3x IQR): sinalizados, NÃO removidos
        lo, hi = o[v].quantile([0.01, 0.99])
        o[f"{v}_w"] = o[v].clip(lo, hi)                  # versão winsorizada p1-p99 (análise de sensibilidade)
    log("E9", "Outliers extremos (3x IQR) sinalizados e versões winsorizadas p1-p99 criadas; nenhum removido "
              "(valores plausíveis: itens caros, destinos remotos)", len(o), len(o))

    # ------------------------------------------------ avaliação de normalização
    cand = {
        "preco_total": "R$", "frete_total": "R$", "frete_pct": "razão frete/preço",
        "peso_total_g": "g", "dias_entrega": "dias", "dias_atraso_pos": "dias", "prazo_estimado": "dias",
        "parcelas_max": "nº", "n_itens": "nº",
    }
    linhas = []
    for v, un in cand.items():
        x = o[v].dropna()
        xl = np.log1p(x)
        adota = abs(stats.skew(x)) > 1
        linhas.append({
            "variavel": v, "unidade": un, "min": x.min(), "mediana": x.median(), "max": x.max(),
            "desvio_padrao": x.std(), "assimetria": stats.skew(x), "curtose_excesso": stats.kurtosis(x),
            "assimetria_log1p": stats.skew(xl), "curtose_log1p": stats.kurtosis(xl),
            "log1p_adotado": bool(adota and stats.skew(xl) < stats.skew(x)),
        })
        if adota and stats.skew(xl) < stats.skew(x):
            o[f"{v}_log"] = np.log1p(o[v])
            base = f"{v}_log"
        else:
            base = v
        o[f"{v}_z"] = (o[base] - o[base].mean()) / o[base].std()
    norm = pd.DataFrame(linhas).round(3)
    norm.to_csv(C.TABLES / "04_normalizacao_assimetria.csv", index=False)
    print(norm[["variavel", "min", "max", "assimetria", "assimetria_log1p", "log1p_adotado"]].to_string(index=False))

    fig, axes = plt.subplots(2, 4, figsize=(7.2, 4.0))
    for j, (v, tit) in enumerate([("preco_total", "Preço total (R$)"), ("frete_total", "Frete total (R$)"),
                                  ("peso_total_g", "Peso total (g)"), ("dias_entrega", "Dias até a entrega")]):
        x = o[v].dropna()
        axes[0, j].hist(x.clip(upper=x.quantile(0.995)), bins=50, color=AZUL)
        axes[0, j].set_title(f"{tit}\nassimetria = {br(stats.skew(x), 1)}", fontsize=7.5, loc="left")
        xl = np.log1p(x)
        axes[1, j].hist(xl, bins=50, color=LARANJA)
        axes[1, j].set_title(f"log(1+x)\nassimetria = {br(stats.skew(xl), 1)}", fontsize=7.5, loc="left")
        axes[0, j].tick_params(labelsize=6.5)
        axes[1, j].tick_params(labelsize=6.5)
        virgula(axes[1, j], x=True)
        axes[0, j].xaxis.set_major_locator(MaxNLocator(5))
        axes[0, j].set_yticklabels([])
        axes[1, j].set_yticklabels([])
    fig.suptitle("Linha de cima: escala original (cortada em p99,5). Linha de baixo: log(1+x).", x=0.01, ha="left", fontsize=8, color=TEXTO2)
    fig.tight_layout()
    fig.savefig(C.FIGS / "f02_normalizacao_log.png")
    plt.close(fig)

    # ------------------------------------------------------------------- saída
    o = o.drop(columns=["order_status"])
    o.to_parquet(C.PROCESSED / "pedidos_analiticos.parquet", index=False)
    pd.DataFrame(LOG).to_csv(C.TABLES / "03_log_limpeza.csv", index=False)

    dic = {
        "order_id": "Identificador do pedido", "customer_unique_id": "Identificador real do cliente",
        "order_purchase_timestamp": "Data/hora da compra", "dias_entrega": "Dias entre compra e entrega ao cliente",
        "prazo_estimado": "Dias entre compra e data estimada de entrega",
        "dias_atraso": "Dias de atraso (data de entrega - data estimada, em datas de calendário); >0 = atrasou",
        "atrasado": "1 se entregue após a data estimada", "dias_atraso_pos": "Dias de atraso (0 se no prazo)",
        "review_score": "Nota da avaliação (1 a 5)", "nota_baixa": "1 se nota <= 2 (insatisfação)",
        "preco_total": "Soma dos preços dos itens (R$)", "frete_total": "Soma dos fretes (R$)",
        "frete_pct": "Frete / preço dos itens", "peso_total_g": "Soma dos pesos dos produtos (g)",
        "n_itens": "Quantidade de itens no pedido", "n_vendedores": "Quantidade de vendedores distintos",
        "todos_mesmo_estado": "1 se todos os vendedores estão na mesma UF do cliente",
        "customer_state": "UF do cliente", "regiao": "Região do cliente", "uf_vendedor": "UF do vendedor do item mais caro",
        "categoria_principal": "Categoria (EN) do item mais caro", "tipo_pagamento": "Forma de pagamento de maior valor",
        "parcelas_max": "Maior número de parcelas", "pagamento_total": "Valor total pago (R$)",
        "flag_cronologia": "1 se há datas em ordem impossível", "mes_compra": "Mês da compra",
        "*_log": "log(1+x) da variável (apenas se assimétrica)", "*_z": "Padronização z-score da variável (ou de seu log)",
        "*_w": "Versão winsorizada p1-p99", "out_*": "Sinalizador de outlier extremo (3x IQR)",
    }
    pd.DataFrame({"variavel": dic.keys(), "descricao": dic.values()}).to_csv(
        C.TABLES / "03b_dicionario_dados_final.csv", index=False)

    print(f"\nTabela analítica: {o.shape[0]:,} pedidos x {o.shape[1]} variáveis")
    print("Com avaliação:", int(o.tem_avaliacao.sum()))


if __name__ == "__main__":
    main()
