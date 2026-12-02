#!/usr/bin/env bash
# Executa o projeto do zero, na ordem correta.
set -euo pipefail
cd "$(dirname "$0")"
python src/01_obter_dados.py
python src/02_importar_e_perfilar.py
python src/03_limpeza_preparacao.py
python src/04_analises_estatisticas.py
echo "Concluído. Tabelas em outputs/tables, gráficos em outputs/figures."
