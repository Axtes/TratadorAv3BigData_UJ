import matplotlib as mpl
from matplotlib.ticker import FuncFormatter

AZUL = "#257de0"      # série 1
LARANJA = "#f47230"   # série 2
AQUA = "#00b894"
VERMELHO = "#ec4647"
TEXTO = "#191919"
TEXTO2 = "#666666"
GRADE = "#e6e6e6"
SEQ = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#1b64be", "#0e3d7e"]  # azul claro -> escuro
DIV_NEG, DIV_MID, DIV_POS = "#ec4647", "#efefef", "#257de0"


def br(x, d=1):
    """Formata número no padrão brasileiro (vírgula decimal, sinal de menos tipográfico)."""
    return f"{x:.{d}f}".replace(".", ",").replace("-", "\u2212")


def _fmt_virgula(v, pos=None):
    return f"{v:g}".replace(".", ",").replace("-", "\u2212")


def virgula(ax, x=False, y=False):
    """Usa vírgula decimal nos rótulos dos eixos indicados."""
    if x:
        ax.xaxis.set_major_formatter(FuncFormatter(_fmt_virgula))
    if y:
        ax.yaxis.set_major_formatter(FuncFormatter(_fmt_virgula))


def aplicar_estilo():
    mpl.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 160,
            "savefig.bbox": "tight",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": GRADE,
            "axes.labelcolor": TEXTO2,
            "axes.titlecolor": TEXTO,
            "axes.titlesize": 9.5,
            "axes.labelsize": 8.5,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRADE,
            "grid.linewidth": 0.7,
            "axes.axisbelow": True,
            "xtick.color": TEXTO2,
            "ytick.color": TEXTO2,
            "text.color": TEXTO,
            "font.size": 8.5,
            "legend.frameon": False,
            "legend.fontsize": 8,
            "lines.linewidth": 2,
        }
    )
