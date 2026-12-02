"""
02 - Importação para Parquet e diagnóstico de qualidade (perfilamento).

Entradas : data/raw/*.csv
Saídas   : data/interim/*.parquet           (tabelas tipadas, ainda SEM tratamento)
           outputs/tables/01_perfil_nulos.csv
           outputs/tables/02_problemas_qualidade.csv
           outputs/tables/02b_formatos_tamanho.csv
           outputs/figures/f01_nulos.png

Nenhum dado é alterado aqui: o objetivo é MEDIR os problemas. As decisões de
tratamento ficam registradas na coluna "tratamento" e são executadas no script 03.
"""
import re
import unicodedata

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config as C
from estilo import aplicar_estilo, br, AZUL, LARANJA, TEXTO2

aplicar_estilo()

DATAS = {
    "orders": [
        "order_purchase_timestamp",
        "order_approved_at",
        "order_delivered_carrier_date",
        "order_delivered_customer_date",
        "order_estimated_delivery_date",
    ],
    "order_items": ["shipping_limit_date"],
    "order_reviews": ["review_creation_date", "review_answer_timestamp"],
}
TABELAS = {
    "orders": "olist_orders_dataset.csv",
    "order_items": "olist_order_items_dataset.csv",
    "order_payments": "olist_order_payments_dataset.csv",
    "order_reviews": "olist_order_reviews_dataset.csv",
    "customers": "olist_customers_dataset.csv",
    "products": "olist_products_dataset.csv",
    "sellers": "olist_sellers_dataset.csv",
    "category_translation": "product_category_name_translation.csv",
}


def sem_acento(s):
    return unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode()


def iqr_outliers(x, k=1.5):
    q1, q3 = x.quantile([0.25, 0.75])
    i = q3 - q1
    return ((x < q1 - k * i) | (x > q3 + k * i)).sum()


def main():
    t = {}
    formatos = []
    for nome, arq in TABELAS.items():
        df = pd.read_csv(C.RAW / arq, low_memory=False)
        for c in DATAS.get(nome, []):
            df[c] = pd.to_datetime(df[c], errors="coerce")
        t[nome] = df
        destino = C.INTERIM / f"{nome}.parquet"
        df.to_parquet(destino, index=False)
        formatos.append(
            {
                "tabela": nome,
                "registros": len(df),
                "variaveis": df.shape[1],
                "csv_mb": round((C.RAW / arq).stat().st_size / 1e6, 2),
                "parquet_mb": round(destino.stat().st_size / 1e6, 2),
            }
        )
    fm = pd.DataFrame(formatos)
    fm.loc[len(fm)] = ["TOTAL", fm.registros.sum(), np.nan, fm.csv_mb.sum(), fm.parquet_mb.sum()]
    fm.to_csv(C.TABLES / "02b_formatos_tamanho.csv", index=False)
    print(fm.to_string(index=False))

    o, it, pg, rv = t["orders"], t["order_items"], t["order_payments"], t["order_reviews"]
    cu, pr, se, tr = t["customers"], t["products"], t["sellers"], t["category_translation"]

    # ---------- 1. Perfil de nulos -----------------------------------------
    linhas = []
    for nome, df in t.items():
        for c in df.columns:
            n = int(df[c].isna().sum())
            linhas.append({"tabela": nome, "coluna": c, "n_nulos": n,
                           "pct_nulos": round(100 * n / len(df), 2)})
    nulos = pd.DataFrame(linhas)
    nulos.to_csv(C.TABLES / "01_perfil_nulos.csv", index=False)

    # ---------- 2. Catálogo de problemas de qualidade ------------------------
    entregues = o[o.order_status == "delivered"]
    p = []  # (id, tabela, problema, n, base, tratamento)

    def add(tabela, problema, n, base, tratamento):
        p.append({"tabela": tabela, "problema": problema, "n_afetados": int(n),
                  "base": int(base), "pct": round(100 * n / base, 3), "tratamento": tratamento})

    # orders
    add("orders", "Data de aprovação ausente", o.order_approved_at.isna().sum(), len(o),
        "Mantida como NaT; não é usada nas métricas centrais")
    add("orders", "Data de postagem (transportadora) ausente", o.order_delivered_carrier_date.isna().sum(), len(o),
        "Mantida como NaT")
    add("orders", "Data de entrega ao cliente ausente (todos os status)",
        o.order_delivered_customer_date.isna().sum(), len(o),
        "Esperado para pedidos não entregues; mantida como NaT")
    add("orders", "Pedido 'delivered' SEM data de entrega ao cliente",
        entregues.order_delivered_customer_date.isna().sum(), len(entregues),
        "Removido da análise de prazo (não há como calcular atraso)")
    add("orders", "Pedido NÃO entregue com data de entrega preenchida",
        ((o.order_status != "delivered") & o.order_delivered_customer_date.notna()).sum(), len(o),
        "Excluído do recorte (análise restrita a status 'delivered')")
    add("orders", "Postagem anterior à aprovação (cronologia impossível)",
        (o.order_delivered_carrier_date < o.order_approved_at).sum(), len(o),
        "Sinalizada; durações derivadas (aprovação→postagem) ficam NaN nesses casos")
    add("orders", "Entrega ao cliente anterior à postagem (cronologia impossível)",
        (o.order_delivered_customer_date < o.order_delivered_carrier_date).sum(), len(o),
        "Sinalizada; durações derivadas (postagem→entrega) ficam NaN nesses casos")
    add("orders", "Pedido sem nenhum item em order_items", (~o.order_id.isin(it.order_id)).sum(), len(o),
        "Esperado em pedidos cancelados/indisponíveis; nenhum pedido entregue é afetado")
    add("orders", "Pedido sem registro de pagamento", (~o.order_id.isin(pg.order_id)).sum(), len(o),
        "Mantido; variáveis de pagamento ficam NaN")
    add("orders", "Pedido sem avaliação", (~o.order_id.isin(rv.order_id)).sum(), len(o),
        "Mantido na análise logística; excluído das análises de nota")
    # reviews
    add("order_reviews", "review_id duplicado", rv.review_id.duplicated().sum(), len(rv),
        "Tratado junto com a deduplicação por pedido")
    multi = rv.order_id.value_counts()
    add("order_reviews", "Pedido com mais de uma avaliação", (multi > 1).sum(), rv.order_id.nunique(),
        "Mantida apenas a avaliação mais recente (review_answer_timestamp)")
    add("order_reviews", "Título do comentário ausente", rv.review_comment_title.isna().sum(), len(rv),
        "Variável de texto não utilizada; mantida como NaN")
    add("order_reviews", "Mensagem do comentário ausente", rv.review_comment_message.isna().sum(), len(rv),
        "Variável de texto não utilizada; mantida como NaN")
    add("order_reviews", "Nota fora do intervalo 1-5", (~rv.review_score.between(1, 5)).sum(), len(rv),
        "Nenhum caso; validação mantida no pipeline")
    # payments
    add("order_payments", "Tipo de pagamento 'not_defined'", (pg.payment_type == "not_defined").sum(), len(pg),
        "Mantido como categoria própria (não interfere no recorte entregue)")
    add("order_payments", "Valor de pagamento igual a zero", (pg.payment_value == 0).sum(), len(pg),
        "Mantido (cupom/voucher); não entra em razões")
    add("order_payments", "Parcelas igual a zero", (pg.payment_installments == 0).sum(), len(pg),
        "Parcelas ajustadas para mínimo de 1")
    # items
    add("order_items", "Frete igual a zero", (it.freight_value == 0).sum(), len(it),
        "Mantido (frete grátis legítimo)")
    add("order_items", "Outliers de preço (IQR 1,5x)", iqr_outliers(it.price), len(it),
        "Mantidos e sinalizados; análises robustas (postos/log)")
    add("order_items", "Outliers de frete (IQR 1,5x)", iqr_outliers(it.freight_value), len(it),
        "Mantidos e sinalizados; análises robustas (postos/log)")
    # products
    add("products", "Categoria do produto ausente", pr.product_category_name.isna().sum(), len(pr),
        "Categoria 'sem_categoria'")
    sem_trad = pr.product_category_name.dropna()
    sem_trad = (~sem_trad.isin(tr.product_category_name)).sum()
    add("products", "Categoria sem tradução (2 categorias distintas)", sem_trad, len(pr),
        "Tradução manual adicionada")
    add("products", "Peso/dimensões ausentes", pr.product_weight_g.isna().sum(), len(pr),
        "Imputação pela mediana da categoria")
    add("products", "Peso igual a zero g", (pr.product_weight_g == 0).sum(), len(pr),
        "Tratado como inválido (NaN) e imputado pela mediana da categoria")
    add("products", "Colunas com erro de grafia ('lenght'; 2 de 9 colunas)", 2, pr.shape[1],
        "Renomeadas para 'length' no pipeline")
    # sellers
    cidade = se.seller_city.astype(str)
    suja = cidade.str.contains(r"[/\\,@]|\d|\(", regex=True) | cidade.str.contains(r"[^\x00-\x7f]", regex=True)
    add("sellers", "Nome de cidade do vendedor 'sujo' (UF no texto, números, acentos)", suja.sum(), len(se),
        "Normalização (minúsculas, sem acento, corte em '/' ',' etc.)")
    # consistência pagamento x itens
    tot_it = it.assign(v=it.price + it.freight_value).groupby("order_id").v.sum()
    tot_pg = pg.groupby("order_id").payment_value.sum()
    j = pd.concat([tot_it, tot_pg], axis=1, keys=["it", "pg"]).dropna()
    add("order_payments x order_items", "Soma dos pagamentos difere de preço+frete (>R$ 0,05)",
        (abs(j.it - j.pg) > 0.05).sum(), len(j),
        "Mantidos; valor pago não é usado como substituto de preço")
    add("customers", "customer_id único por pedido (cliente real = customer_unique_id)",
        len(cu) - cu.customer_unique_id.nunique(), len(cu),
        "Unidade de análise = pedido; clientes recorrentes identificados por customer_unique_id")

    prob = pd.DataFrame(p)
    prob.insert(0, "id", [f"P{i:02d}" for i in range(1, len(prob) + 1)])
    prob.to_csv(C.TABLES / "02_problemas_qualidade.csv", index=False)
    pd.set_option("display.width", 220, "display.max_colwidth", 70)
    print(prob[["id", "tabela", "problema", "n_afetados", "pct"]].to_string(index=False))

    # variabilidade de grafia em cidades de vendedores
    print("\nCidades de vendedores - únicas (bruto):", se.seller_city.nunique())

    # ---------- 3. Figura: nulos ---------------------------------------------
    d = nulos[nulos.n_nulos > 0].copy()
    d["rotulo"] = d.tabela + "." + d.coluna
    d = d.sort_values("pct_nulos")
    fig, ax = plt.subplots(figsize=(6.6, 0.27 * len(d) + 1.2))
    ax.barh(d.rotulo, d.pct_nulos, color=AZUL, height=0.6)
    ax.tick_params(axis="y", labelsize=7)
    for y, v in enumerate(d.pct_nulos):
        ax.text(v + 0.8, y, f"{br(v, 1)}%", va="center", fontsize=7, color=TEXTO2)
    ax.set_xlabel("% de registros ausentes")
    ax.set_title("Valores ausentes por variável", loc="left")
    ax.set_xlim(0, max(100, d.pct_nulos.max() * 1.12))
    fig.tight_layout()
    fig.savefig(C.FIGS / "f01_nulos.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
