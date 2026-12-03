"""Turns results/*.csv into the paper's table and figure.

    python src/report.py

Table 1:         paper/table1.tex                     test metrics on complete inputs
Figure 1, left:  paper/figures/reliability.pdf        observed diabetes rate against predicted probability
Figure 1, right: paper/figures/missing_features.pdf   AUROC minus that of TAN, against the number of missing answers
"""
import matplotlib.pyplot as plt
import pandas as pd

from data import ROOT

plt.switch_backend("pdf")  # write files, never open a window
RESULTS, PAPER = ROOT / "results", ROOT / "paper"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
# Line style: how a missing feature is handled (marginalized, mean-imputed, or mask-trained).
COLOUR = {"Naive Bayes": "#2a78d6", "TAN": "#eb6834", "Logistic regression": "#1baf7a", "MLP": "#eda100"}
MARKER = {"Naive Bayes": "o", "TAN": "s", "Logistic regression": "^", "MLP": "D"}
METHODS = {"NB-marg": ("Naive Bayes", "-"), "LR-mean": ("Logistic regression", "--"),
           "MLP-mean": ("MLP", "--"), "MLP-mask": ("MLP", ":")}

plt.rcParams.update({
    "font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
    "font.family": "sans-serif", "pdf.fonttype": 42, "text.color": INK, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": MUTED, "axes.linewidth": 0.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.5, "axes.axisbelow": True, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "lines.linewidth": 1.3, "lines.markersize": 4, "lines.markeredgecolor": "white", "lines.markeredgewidth": 0.6,
    "legend.frameon": False, "legend.handlelength": 2.2, "legend.columnspacing": 1.0,
})


def save(fig, name):
    fig.legend(loc="outside lower center", ncol=2)
    (PAPER / "figures").mkdir(exist_ok=True)
    fig.savefig(PAPER / "figures" / name, metadata={"CreationDate": None})
    plt.close(fig)


def table():
    rows = []
    for r in pd.read_csv(RESULTS / "complete_inputs.csv").itertuples():
        cells = [f"{value:.3f}\\,{{\\scriptsize [{low:.3f}, {high:.3f}]}}"
                 for value, low, high in ((r.auroc, r.auroc_lo, r.auroc_hi), (r.nll, r.nll_lo, r.nll_hi))]
        rows.append(" & ".join([r.model, *cells, f"{r.ece:.3f}"]) + r" \\")
    lines = [r"\begin{tabular}{lccc}", r"\toprule", r"Model & AUROC $\uparrow$ & NLL $\downarrow$ & ECE $\downarrow$ \\",
             r"\midrule", rows[0], r"\midrule", *rows[1:], r"\bottomrule", r"\end{tabular}"]
    (PAPER / "table1.tex").write_text("\n".join(lines) + "\n")


def reliability():
    curves = pd.read_csv(RESULTS / "reliability.csv")
    fig, ax = plt.subplots(figsize=(2.4, 2.3), layout="constrained")
    ax.plot([0, 1], [0, 1], color=MUTED, linewidth=0.6, label="Calibrated")
    for model, curve in curves.groupby("model", sort=False):
        ax.plot(curve.predicted, curve.observed, color=COLOUR[model], marker=MARKER[model], label=model)
    ticks = [0, 0.2, 0.4, 0.6, 0.8, 1]
    ax.set(xlim=(0, 1), ylim=(0, 1), xticks=ticks, yticks=ticks, aspect="equal",
           xlabel="Mean predicted probability", ylabel="Observed diabetes rate")
    save(fig, "reliability.pdf")


def missing_features():
    results = pd.read_csv(RESULTS / "missing_features.csv")
    fig, ax = plt.subplots(figsize=(2.4, 2.3), layout="constrained")
    ax.axhline(0, color=COLOUR["TAN"], label="TAN-marg (reference)")
    for method, (model, line) in METHODS.items():
        r = results[results.method == method]
        ax.fill_between(r.k, r.gap_lo, r.gap_hi, color=COLOUR[model], alpha=0.15, linewidth=0)
        ax.plot(r.k, r.auroc_minus_tan, color=COLOUR[model], marker=MARKER[model], linestyle=line, label=method)
    ax.set(xticks=range(0, 21, 4), xlabel="Missing answers per respondent, $k$", ylabel="AUROC minus TAN-marg")
    save(fig, "missing_features.pdf")


if __name__ == "__main__":
    table()
    reliability()
    missing_features()
