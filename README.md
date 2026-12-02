# AV3 – Análises de Negócios com Uso de Big Data

**Atrasos na entrega e insatisfação de clientes no marketplace Olist (e-commerce brasileiro, 2016–2018)**

Disciplina: Análises de Negócios com Uso de Big Data – Trabalho Avaliativo AV3

## Integrantes

| Nome completo |
|---|
| [Antônio Carlos Sá Barreto Ferreira] |
| [David Sobral dos Santos] |
| [Maya Mota de Almeida] |


> Relatório em PDF e vídeo de apresentação: ver links no relatório entregue no Canvas.
> Vídeo: [PREENCHER – link do vídeo] · Repositório: [PREENCHER – link deste repositório]

## Objetivo e problema de negócio

Marketplaces dependem da satisfação do cliente, e a logística é uma das áreas em que a promessa feita no
momento da compra (a data estimada de entrega) pode ser quebrada. Este trabalho investiga, com dados reais de
mais de 96 mil pedidos entregues:

1. **Quanto o atraso na entrega "custa" em satisfação** (nota da avaliação)?
2. **Que fatores logísticos e geográficos estão associados ao atraso** e à nota baixa (1–2)?
3. **Onde o atraso nasce** (aprovação, postagem ou transporte) e **quando/onde ele se concentra**?

A base apresenta problemas reais de qualidade (nulos, cronologia impossível, duplicidades, categorias sem
tradução, cidades "sujas", outliers), todos medidos e tratados nos scripts `02` e `03`.

## Fonte dos dados

| Item | Informação |
|---|---|
| **Base** | *Brazilian E-Commerce Public Dataset by Olist* |
| **Link específico do dataset original** | <https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce> |
| **Licença (original)** | CC BY-NC-SA 4.0 (uso acadêmico, com atribuição à Olist) |
| **Cópia usada para o download automatizado** | <https://github.com/ruan-narici/brazilian-ecommerce-analytics/tree/55114cda24bbbd1f15a218e729a9d310b52ddbb2/src/data> (commit `55114cda24bbbd1f15a218e729a9d310b52ddbb2`, os mesmos CSVs, sem alterações) |
| **Data de acesso** | 01/12/2026 (download dos arquivos pela cópia acima) |
| **Versão do dataset no Kaggle** | [PREENCHER – conferir na página do Kaggle] |
| **Arquivos utilizados (8)** | `olist_orders_dataset.csv`, `olist_order_items_dataset.csv`, `olist_order_payments_dataset.csv`, `olist_order_reviews_dataset.csv`, `olist_customers_dataset.csv`, `olist_products_dataset.csv`, `olist_sellers_dataset.csv`, `product_category_name_translation.csv` |
| **Não utilizado** | `olist_geolocation_dataset.csv` (não é necessário para as análises propostas) |

### Volume

| Medida | Valor |
|---|---|
| Registros nos 8 arquivos | **550.759** |
| Variáveis (soma das 8 tabelas) | 47 |
| Tamanho em CSV | **64,9 MB** (38,5 MB após conversão para Parquet) |
| Registros efetivamente processados | **550.759 (100%)** – nenhuma amostragem |
| Tabela analítica final | 96.470 pedidos entregues × 70 variáveis (95.824 com avaliação) |

Nenhum registro foi duplicado artificialmente. O inventário completo (com SHA-256 de cada arquivo) está em
`outputs/tables/00_inventario_arquivos.csv`.

> **Conferência de integridade:** o script `01` confere o número de registros de cada arquivo com o publicado
> para a base original (todos conferem). Para auditar contra o Kaggle, baixe o `.zip` original, extraia os CSVs em
> `data/raw/` e rode o script `01` novamente: ele não baixa arquivos que já existem e refaz a conferência.

## Organização do repositório

```
.
├── README.md
├── requirements.txt
├── run_all.sh                     # executa tudo na ordem correta
├── src/
│   ├── config.py                  # caminhos, fonte dos dados, parâmetros
│   ├── estilo.py                  # estilo dos gráficos
│   ├── 01_obter_dados.py          # download + inventário dos arquivos
│   ├── 02_importar_e_perfilar.py  # CSV -> Parquet + diagnóstico de qualidade
│   ├── 03_limpeza_preparacao.py   # limpeza, tratamento, normalização, tabela analítica
│   └── 04_analises_estatisticas.py# testes, regressões, gráficos
├── data/                          # (não versionado) raw/ interim/ processed/
└── outputs/
    ├── tables/                    # todas as tabelas (CSV)
    ├── figures/                   # todos os gráficos (PNG)
    └── resultados_chave.json      # números citados no relatório
```

## Ambiente

- Python 3.13.18 (testado; 3.10+ deve funcionar)
- Bibliotecas e versões usadas: pandas 3.0.5 · numpy 2.5.3 · pyarrow 26.0.1 · scipy 1.18.1 · statsmodels 0.15.0 ·
  scikit-learn 1.9.1 · matplotlib 3.11.2
- Dependências: `requirements.txt`

## Como executar (ordem)

```bash
python -m venv .venv && source .venv/bin/activate      # opcional
pip install -r requirements.txt

./run_all.sh          # ou, manualmente e nesta ordem:
python src/01_obter_dados.py            # 1) baixa os CSVs para data/raw e gera o inventário
python src/02_importar_e_perfilar.py    # 2) converte para Parquet e mede os problemas de qualidade
python src/03_limpeza_preparacao.py     # 3) limpa, trata, avalia normalização, cria a tabela analítica
python src/04_analises_estatisticas.py  # 4) análises estatísticas, tabelas e gráficos
```

Tempo total aproximado: 30 segundos. Execute a partir da raiz do repositório. A semente aleatória está em
`src/config.py`; as análises são determinísticas (as saídas de duas execuções completas foram idênticas).

## Resultados: relação entre saídas e código

| Saída | Gerada por | O que mostra |
|---|---|---|
| `00_inventario_arquivos.csv` | `01` | registros, variáveis, tamanho e SHA-256 por arquivo |
| `01_perfil_nulos.csv`, `f01_nulos.png` | `02` | nulos por coluna |
| `02_problemas_qualidade.csv` | `02` | 29 problemas de qualidade medidos e o tratamento adotado |
| `02b_formatos_tamanho.csv` | `02` | CSV × Parquet |
| `03_log_limpeza.csv`, `03b_dicionario_dados_final.csv` | `03` | cada decisão de limpeza com contagens; dicionário da tabela final |
| `04_normalizacao_assimetria.csv`, `f02_normalizacao_log.png` | `03` | avaliação da necessidade de normalização |
| `05_*`, `f03_*` | `04` | estatística descritiva, distribuição de notas e de atraso |
| `06_atraso_vs_nota.csv`, `07_faixas_atraso.csv`, `f04_*` | `04` | efeito do atraso sobre a nota (testes e dose-resposta) |
| `08_*`, `f05_*` | `04` | correlações de Spearman |
| `09_frete_quintis.csv` | `04` | frete relativo × nota |
| `10_por_uf.csv`, `11_por_regiao.csv`, `12_mesmo_estado.csv`, `f06_*`, `f07_*` | `04` | geografia do atraso |
| `13_serie_mensal.csv`, `f08_*` | `04` | evolução mensal |
| `14_etapas_do_atraso.csv` | `04` | em que etapa o atraso se forma |
| `15*_regressao_logistica_nota_baixa*.csv`, `15b_vif.csv`, `f09_*` | `04` | fatores associados à nota baixa |
| `16_regressao_logistica_atraso.csv` | `04` | fatores associados ao atraso |
| `17_sensibilidade_atraso.csv` | `04` | robustez do efeito do atraso |
| `18_categorias_principais.csv` | `04` | descritivo por categoria |

## Principais resultados

- 6,8% dos pedidos chegam **depois** da data estimada; 91,9% chegam **antes**.
- Nota média: **4,29 (no prazo)** × **2,27 (atrasados)**; notas baixas (1–2): **9,3%** × **62,4%**.
- Efeito ajustado do atraso sobre a chance de nota baixa: **OR ≈ 19** (IC 95% 18,0–20,2), estável entre cenários de
  sensibilidade (OR de 14 a 20).
- O atraso se forma sobretudo no **transporte** (postagem → entrega: mediana de 26 dias nos atrasados × 7 nos pontuais).
- Nordeste: **12,7%** de pedidos atrasados (Sudeste: 6,1%). Vendedor e cliente na mesma UF: mediana de 6,6 dias
  contra 12,8 dias.
- Mar/2018 foi o pior mês (19,0% de atraso, nota média 3,81).

Detalhes, métodos, limitações e conclusões estão no relatório.

## Limitações

Estudo observacional (associação, não causalidade); avaliações voluntárias (viés de autosseleção); dados de
2016–2018 de um único marketplace; sem coordenadas no recorte (distância real não foi medida); ~5% das avaliações
foram registradas antes da data de entrega. Ver seção de limitações do relatório.

## Créditos

Dados: Olist e André Sionek (Kaggle). Uso restrito a fins acadêmicos, conforme a licença CC BY-NC-SA 4.0.
