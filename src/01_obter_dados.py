import hashlib
import sys
import urllib.request

import pandas as pd

import config as C


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for bloco in iter(lambda: f.read(1 << 20), b""):
            h.update(bloco)
    return h.hexdigest()


def baixar(nome):
    destino = C.RAW / nome
    if destino.exists() and destino.stat().st_size > 0:
        print(f"[ok] {nome} já existe")
        return
    url = C.MIRROR_BASE + nome
    print(f"[baixando] {url}")
    urllib.request.urlretrieve(url, destino)


def main():
    for nome in C.ARQUIVOS:
        baixar(nome)

    linhas = []
    for nome, esperado in C.ARQUIVOS.items():
        caminho = C.RAW / nome
        df = pd.read_csv(caminho, low_memory=False)
        linhas.append(
            {
                "arquivo": nome,
                "registros": len(df),
                "variaveis": df.shape[1],
                "registros_esperados": esperado,
                "confere": len(df) == esperado,
                "tamanho_mb": round(caminho.stat().st_size / 1e6, 2),
                "sha256": sha256(caminho),
            }
        )
    inv = pd.DataFrame(linhas)
    inv.to_csv(C.TABLES / "00_inventario_arquivos.csv", index=False)
    print(inv.drop(columns="sha256").to_string(index=False))
    print(
        f"\nTotal: {inv.registros.sum():,} registros em {len(inv)} arquivos, "
        f"{inv.tamanho_mb.sum():.1f} MB (CSV)"
    )
    if not inv["confere"].all():
        print("ATENÇÃO: algum arquivo não tem o número de registros esperado.")
        sys.exit(1)


if __name__ == "__main__":
    main()
