""" ABOUT THIS FILE.
    Plots only : it reads the results of simulations_bat.py (the batch that explores one axis at a time around a baseline case)
    and draws the few figures that justify the hyperparameters chosen for simulations_bat_rho.py. It runs no optimization at all,
    everything comes from simulations_bat/results/batch_nobel-eu-2025.pkl.

    The question this batch answers is not "how much does the dynamic model save" but "which of the four axes, and which W, are
    worth spending a 20 hour batch on". The answer is written in hyperparameters.txt next to the figures.

    Created on September 20th, 2026 by Enzo Henry
"""

import simulations_bat as sb   # for gain_table, aggregate_gain and latex_safe : the gain is defined there, it is not redefined here
import matplotlib.pyplot as plt
import numpy as np
import pickle
from pathlib import Path

plt.rcParams["text.usetex"] = True # to use LaTeX in the plots
plt.rcParams["font.family"] = "serif"
# same convention as simulations_bat_rho : the sizes are those of a BASE_WIDTH-wide figure, wider ones get them scaled up so
# that every figure reads the same once brought to a common width. See new_figure.
BASE_WIDTH = 8.0
BASE_FONT = 16
WIDE_SCALE = 1.75
DATE_TICK_STEP = 2   # one date label out of two, otherwise 40 of them overlap at the size above

BATCH_NAME = "nobel-eu-25d-2025"
RESULTS_PKL = Path(__file__).resolve().parent / "simulations_bat" / "results" / f"batch_{BATCH_NAME}.pkl"

OUTPUT_DIR = Path(__file__).resolve().parent / "simulations_bat_plots"
PLOTS_DIR = OUTPUT_DIR / "plots"
PDF_DIR = Path(__file__).resolve().parent / "Figures_bat1"   # the ready-to-include figures, next to Figures_bat2 which holds the rho batch's
OUT_CONSOLE = OUTPUT_DIR / "out_console_plots.txt"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
if __name__ == "__main__":
    OUT_CONSOLE.write_text("")
def print_out(x):
    print(x)
    with OUT_CONSOLE.open("a", encoding="utf-8") as f:
        f.write(f"{x}\n")

sb.print_out = print_out   # so the rejection notice of sb.gain_table lands in this log and not in the batch's own

W_COLORS = plt.cm.viridis(np.linspace(0.05, 0.85, 3))   # one stable color per W, shared by every figure
# the W curves land almost on top of each other -- which is the very result this batch is here to show -- so each one gets its
# own dash pattern and marker : without that the hidden curve looks like a missing one rather than like a coincident one.
W_STYLES = [("-", "o"), ("--", "s"), (":", "^")]

# x-axis caption, figure title, and whether the axis carries a NUMERIC quantity whose spacing means something.
# The durations are 6, 12, 24, 36 : evenly spaced ticks would draw 6 -> 12 (a doubling) as wide as 24 -> 36 (+50%) and
# flatten the curvature that is the whole point of the axis. The dates are irregular samples of the year and the label
# is what identifies them, so they stay categorical.
AXIS_LABELS = {
    "duration": (r"Duration $N$ (time slots)", "duration", True),
    "date":     (r"Date", "date", False),
    "hour":     (r"Starting hour (UTC)", "starting hour", True),
    "rho":      (r"Load factor $\rho$", "load factor", True),
}


def latex_safe(text):
    return sb.latex_safe(text)


def new_figure(width, height):
    """ a figure whose text is scaled with its width, so an 8 inch and a 14 inch figure still read the same once shrunk into the paper """
    scale = min(width / BASE_WIDTH, WIDE_SCALE)
    plt.rcParams.update({
        "font.size": BASE_FONT * scale,
        "axes.titlesize": (BASE_FONT + 1) * scale,
        "axes.labelsize": BASE_FONT * scale,
        "xtick.labelsize": (BASE_FONT - 1) * scale,
        "ytick.labelsize": (BASE_FONT - 1) * scale,
        "legend.fontsize": (BASE_FONT - 1) * scale,
    })
    return plt.subplots(figsize=(width, height), constrained_layout=True)


def save_figure(fig, figname = "figure"):
    """ saves the figure as an svg and as an adjustable python pickle, in simulations_bat_plots/plots """
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(PLOTS_DIR / f"{figname}.svg", format="svg")
    with open(PLOTS_DIR / f"{figname}.pkl", "wb") as file:
        pickle.dump(fig, file)
    print_out(f"Figure saved as '{figname}.svg' and '{figname}.pkl' in {PLOTS_DIR}")


def save_pdfs(plots_dir = PLOTS_DIR, pdf_dir = PDF_DIR):
    """
        re-saves every pickled figure of plots_dir as a PDF in pdf_dir, for inclusion in the paper. \n
        Going through the pickle rather than converting the SVG keeps matplotlib's own vector output and its LaTeX rendering :
        no raster anywhere, and the fonts are embedded, which is what IEEE asks for.
    """
    pdf_dir.mkdir(parents=True, exist_ok=True)
    for pkl in sorted(plots_dir.glob("*.pkl")):
        with open(pkl, "rb") as file:
            fig = pickle.load(file)
        pdf = pdf_dir / f"{pkl.stem}.pdf"
        fig.savefig(pdf, format="pdf")
        plt.close(fig)   # the reloaded figures are not the ones plot_all left open, they would pile up otherwise
        print_out(f"PDF saved as '{pdf.name}' in {pdf_dir}")


def load_results(path = RESULTS_PKL):
    with open(path, "rb") as file:
        results = pickle.load(file)
    print_out(f"{len(results)} results read from '{path.name}'")
    return results


def distinct_entries(table, W):
    """
        the entries of one W, pooled over the four axes, each physical scenario counted ONCE. \n
        The baseline case belongs to the four axes at the same time (duration=24, date=30/06, hour=06h and rho=11% are the very
        same optimization, reused as is by run_batch), so pooling the axes naively would weigh it four times in the total.
        A scenario is identified by what actually defines it : its model, its duration, its date and its starting hour.
    """
    seen, entries = set(), []
    for axis in table:
        for entry in table[axis].get(W, []):
            key = (entry["model_name"], entry["N"], entry["date"], entry["hour"])
            if key in seen:
                continue
            seen.add(key)
            entries.append(entry)
    return entries


def plot_gain_vs_W(results, model_name = BATCH_NAME):
    """ gain of each W over the whole batch (cumulated saving over cumulated static cost) """
    table = sb.gain_table(results)
    W_list = sorted({W for axis in table for W in table[axis]})
    aggregates = [sb.aggregate_gain(distinct_entries(table, W)) for W in W_list]
    best_static_aggregates = [sb.aggregate_gain(distinct_entries(table, W), "best_static_cost", "best_static_gain") for W in W_list]

    fig, ax = new_figure(8, 5)
    x = np.arange(len(W_list))
    ax.bar(x - 0.2, [gain for gain, _ in aggregates], width=0.4, color=W_COLORS)
    ax.bar(x + 0.2, [gain for gain, _ in best_static_aggregates], width=0.4, color=W_COLORS, hatch='//', alpha=0.6)
    for index, ((gain, _), (best_gain, _)) in enumerate(zip(aggregates, best_static_aggregates)):
        ax.text(index - 0.2, gain, f"{gain:.2f}\\%", ha='center', va='bottom' if gain >= 0 else 'top', fontsize=BASE_FONT - 5)
        ax.text(index + 0.2, best_gain, f"{best_gain:.2f}\\%", ha='center', va='bottom' if best_gain >= 0 else 'top', fontsize=BASE_FONT - 5)
    ax.axhline(0, color='k', linewidth=0.8)
    ax.margins(y=0.14)   # room above the bar for the value written on top of it
    ax.set_xticks(x)
    ax.set_xticklabels([rf"$W={W}$" for W in W_list])
    ax.set_xlabel(r"Lookahead window $W$")
    ax.set_ylabel(r"Gain (\%)")
    fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, facecolor='0.6', label="vs YMP"), plt.Rectangle((0, 0), 1, 1, facecolor='0.6', hatch='//', alpha=0.6, label="vs DBMP")], ncol=2, loc='outside lower center')
    ax.grid()

    save_figure(fig, f"gain_vs_W_mean_{model_name}")
    return fig


def plot_gain_vs_W_box(results, model_name = BATCH_NAME):
    """ distribution of the per-scenario gain for each W : median, quartiles, whiskers and outliers """
    table = sb.gain_table(results)
    W_list = sorted({W for axis in table for W in table[axis]})
    gains = [[entry["gain"] for entry in distinct_entries(table, W)] for W in W_list]

    fig, ax = new_figure(8, 5)
    x = np.arange(len(W_list))
    boxes = ax.boxplot(gains, positions=x, widths=0.5, patch_artist=True, medianprops=dict(color='k'))
    for patch, color in zip(boxes["boxes"], W_COLORS):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)
    ax.axhline(0, color='k', linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([rf"$W={W}$" for W in W_list])
    ax.set_xlabel(r"Lookahead window $W$")
    ax.set_ylabel(r"Gain vs YMP (\%)")
    ax.grid()

    save_figure(fig, f"gain_vs_W_box_{model_name}")
    return fig


def plot_gain_vs_axis(results, axis, model_name = BATCH_NAME):
    """
        gain along one axis of the batch, one curve per W. \n
        An axis that only holds one value is skipped, with a line in the log saying so : an axis whose list was set to a single
        element in simulations_bat.py carries no curve at all, which is a result in itself (see hyperparameters.txt).
    """
    table = sb.gain_table(results)
    if axis not in table:
        print_out(f"No result for the '{axis}' axis, figure skipped")
        return
    W_list = sorted(table[axis].keys())
    reference = max(table[axis].values(), key=len)
    labels = [entry["label"] for entry in reference]
    if len(labels) < 2:
        print_out(f"The '{axis}' axis holds a single value ({labels[0]}), there is no curve to draw : figure skipped")
        return
    xlabel, title, numeric = AXIS_LABELS[axis]
    wide = len(labels) > 8      # the date axis needs the room, the duration and hour axes do not
    step = DATE_TICK_STEP if wide else 1
    # on a numeric axis a point sits at its own value, so the spacing between the durations is drawn to scale ;
    # on a categorical one it sits at its rank, and the label is what carries the meaning
    position = ({entry["label"]: entry["value"] for entry in reference} if numeric
                else {label: index for label, index in zip(labels, range(len(labels)))})
    ticks = [position[label] for label in labels]

    fig, ax = new_figure(*((14, 6) if wide else (8, 5)))
    for index, W in enumerate(W_list):
        points = sorted((position[entry["label"]], entry["gain"]) for entry in table[axis][W] if entry["label"] in position)
        linestyle, marker = W_STYLES[index % len(W_STYLES)]
        ax.plot([p[0] for p in points], [p[1] for p in points], linestyle=linestyle, marker=marker, markersize=5,
                linewidth=1.8, color=W_COLORS[index % len(W_COLORS)], label=rf"$W={W}$")
    ax.axhline(0, color='k', linewidth=0.8)
    ax.set_xticks(ticks[::step])
    ax.set_xticklabels([sb.display_label(label) for label in labels[::step]], rotation=45 if wide else 0)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(r"Gain vs YMP (\%)")
    ax.legend()
    ax.grid()

    save_figure(fig, f"gain_vs_{axis}_{model_name}")
    return fig


def print_summary(results):
    """ the numbers the description in hyperparameters.txt is built on, printed so they can be checked """
    table = sb.gain_table(results)
    W_list = sorted({W for axis in table for W in table[axis]})

    print_out(f"\n===== Gain per lookahead window over the annual mean price static, over the distinct scenarios of the batch (vs BMP : over the best mean price static)")
    print_out(f"{'W':>4s} {'n':>5s} {'gain':>9s} {'std':>9s} {'median':>9s} {'best':>9s} {'worst':>9s} {'vs BMP':>9s} {'migr.':>8s} {'time/slot':>10s}")
    for W in W_list:
        entries = distinct_entries(table, W)
        gains = [entry["gain"] for entry in entries]
        gain, deviation = sb.aggregate_gain(entries)
        best_static_gain = sb.aggregate_gain(entries, "best_static_cost", "best_static_gain")[0]
        print_out(f"{W:>4d} {len(entries):>5d} {gain:8.3f}% {deviation:8.3f}% {np.median(gains):8.3f}% {np.max(gains):8.3f}% {np.min(gains):8.3f}% {best_static_gain:8.3f}% "
                  f"{np.mean([e['migrations'] for e in entries]):8.0f} {np.mean([e['optim_duration'] for e in entries]):9.2f}s")

    print_out(f"\n===== Gain per axis and per W (the axes are not disjoint : the baseline case belongs to all four)")
    print_out(f"{'axis':>10s} {'values':>7s} " + " ".join(f"{'W='+str(W):>10s}" for W in W_list))
    for axis in ("duration", "date", "hour", "rho"):
        if axis not in table:
            continue
        n_values = len(max(table[axis].values(), key=len))
        print_out(f"{axis:>10s} {n_values:>7d} " + " ".join(f"{sb.aggregate_gain(table[axis][W])[0]:9.3f}%" for W in W_list))

    print_out(f"\n===== Starting hour, scenario by scenario (all of them on the same day, {table['hour'][W_list[0]][0]['date']})")
    for W in W_list:
        entries = sorted(table["hour"][W], key=lambda entry: entry["value"])
        print_out(f"  W={W} : " + "   ".join(f"{entry['label']} = {entry['gain']:5.2f}%" for entry in entries))


def plot_all(results, model_name = BATCH_NAME):
    """ every figure of this study, in the order they are meant to be read """
    plot_gain_vs_W(results, model_name)
    plot_gain_vs_W_box(results, model_name)
    for axis in ("duration", "date", "hour", "rho"):
        plot_gain_vs_axis(results, axis, model_name)


if __name__ == "__main__":
    results = load_results()
    print_summary(results)
    plot_all(results)
    save_pdfs()
    plt.show()
