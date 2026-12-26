"""
    Carbon-aware clone of simulations.py : runs the individual scenario for several weights eta of the price in the blended
    signal eta * price + (1 - eta) * carbon_intensity * homogeneity (see optimiser.py), for W=1 against the static
    baselines of the batch (DBMP / DBMCI, YMP / YMCI, see BASELINES), and for the load factors rho of simulations_bat_rho.py
    (one model of load_models.json per rho). The myopic statics (best price / carbon intensity at deployment, W=-1) are
    left out : the price at deployment says little about the rest of the day, they were only a weaker DBMP.

    Every run is appended to a pickle as soon as it ends, so an interrupted campaign resumes where it stopped, and the
    figures can be redrawn without solving anything. The figures are made to be called from simulation_eta.ipynb, which
    keeps them, and are also saved as SVG in figures/. The plotting helpers (new_figure, zone_colors...) are copies of the
    ones of trace_energy_prices.py, which can't be imported from here without the ENTSO-E token in the working directory.

    Created on November 18th, 2026 by Enzo Henry
"""

import contextlib
import pickle
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from optimiser import NetworkMapping, json_parser, ROOT, HOMOGENEITY, CARBON_ZONE_OVERRIDE

plt.rcParams["text.usetex"] = True # to use LaTeX in the plots
plt.rcParams["font.family"] = "serif"
# same sizing as simulations_bat_rho and trace_energy_prices
BASE_WIDTH = 8.0    # inches. The reference width the font sizes below are written for
BASE_FONT = 16      # pt at BASE_WIDTH
WIDE_SCALE = 1.75   # cap of the scaling
DATE_TICK_STEP = 2  # one time label out of two

HERE = Path(__file__).resolve().parent
MODEL_FILE = ROOT / "load_models.json"     # where the generated rho models live, same file as the batch
TIME_LIMIT = 300 # s, same as the batches : at rho = 75 % a few W=1 solves reach it (worst gap 17 % in simulations_bat_rho), it is 1200 s in simulations.py
MIP_GAP = None   # relative gap at which Gurobi stops, None keeps its default (0.01 %). Changed by simulation_W.py for the long windows
RELAXED = False  # integrality on w=0 only (see optimiser.NetworkMapping), as optim_relaxed.py in the price-only simulations
FIGURES_DIR = HERE / "figures"             # not plots/, which the .gitignore of the repository excludes everywhere
RESULTS_DIR = HERE / "results"


def W_label(W):
    """
        the static W=0 is the daily best mean of the signal of its eta (DBM) : DBMP at eta=1, DBMCI at eta=0, see static_name.
        YMP / YMCI = Yearly mean price / carbon intensity
    """
    return {-2: r"Yearly mean price / CI", 0: r"Daily best mean (DBM)"}.get(W, rf"$W={W}$")


def W_short_label(W):
    return {-2: r"YMP / YMCI", 0: r"DBM"}.get(W, rf"$W={W}$")


def W_text_label(W):
    """ W_short_label without LaTeX, for the tables """
    return {-2: "YMP/YMCI", 0: "DBM"}.get(W, f"W={W}")


# the static baselines of simulation_bat_rho (STATIC_LABELS there) as (W, eta) runs : the price ones at eta=1, their carbon
# twins at eta=0. YMP / YMCI (W=-2) is run at eta=1 only, its uniform signal makes the placement independent of eta
BASELINES = {"DBMP": (0, 1), "DBMCI": (0, 0), "YMP/YMCI": (-2, 1)}
BASELINE_COLORS = {"DBMP": "#2a78d6", "YMP/YMCI": "#eb6834", "DBMCI": "#eda100"}   # same as BASELINE_SERIES of simulation_bat_rho
BASELINE_TEX = {"DBMP": r"DBMP", "DBMCI": r"DBMCI", "YMP/YMCI": r"YMP / YMCI"}
# the static baselines always come in pairs, price side and carbon side : where DBMP is drawn, DBMCI is too
STATIC_MARKERS = {"DBMP": 's', "DBMCI": '^'}


def static_name(eta):
    """ name of the daily best mean static (W=0) at eta : DBMP for the price alone, DBMCI for the carbon alone, DBM of the blended signal in between """
    return {1: "DBMP", 0: "DBMCI"}.get(eta, "DBM")


def eta_ticklabels(eta_list, static=False):
    """ eta=... tick labels. static : the name of the static at the price-only and carbon-only ends on a second line (plain text, a line break can't sit in a math group) """
    return [rf"$\eta={eta:g}$" + (f"\n({static_name(eta)})" if static and eta in (0, 1) else "") for eta in eta_list]


def mark_static_ends(ax, points, color, size=13):
    """ hollow DBMP and DBMCI markers on the two ends of a DBM curve, points = {"DBMP": (x, y), "DBMCI": (x, y)} """
    for label, (x, y) in points.items():
        ax.plot(x, y, linestyle='none', marker=STATIC_MARKERS[label], markersize=size, markerfacecolor='none', markeredgewidth=2, color=color, zorder=5)


def static_handles(color='k'):
    """ legend entries of the DBMP and DBMCI markers """
    return [plt.Line2D([], [], linestyle='none', marker=marker, markersize=11, markerfacecolor='none', markeredgewidth=2, color=color, label=label)
            for label, marker in STATIC_MARKERS.items()]


def curve_W(W_list):
    """ the W's drawn as one curve over the eta's : YMP / YMCI has a single run, and its bill and emissions are those of a flat yearly tariff and emission factor """
    return [W for W in W_list if W >= 0]


# -------------------------------------------------------------------------------------------------------------------
# plotting helpers
# -------------------------------------------------------------------------------------------------------------------

def new_figure(width, height, nrows=1, ncols=1, **kwargs):
    """
        copy of simulations_bat_rho.new_figure : a figure whose text is scaled with its width, capped at WIDE_SCALE.
        rcParams are set BEFORE the figure is built, since every artist reads its size at creation. Extra arguments go to plt.subplots.

        Returns: (fig, ax), same as plt.subplots
    """
    scale = min(width / BASE_WIDTH, WIDE_SCALE)
    plt.rcParams.update({
        "font.size": BASE_FONT * scale,
        "axes.titlesize": (BASE_FONT + 1) * scale,
        "axes.labelsize": BASE_FONT * scale,
        "xtick.labelsize": (BASE_FONT - 1) * scale,
        "ytick.labelsize": (BASE_FONT - 1) * scale,
        "legend.fontsize": (BASE_FONT - 1) * scale,
    })
    return plt.subplots(nrows, ncols, figsize=(width, height), constrained_layout=True, **kwargs)


# legend spacings, in font-size units, tighter than matplotlib's defaults (copied from trace_energy_prices)
COMPACT_LEGEND = dict(handlelength=1.2, handletextpad=0.4, columnspacing=0.9, labelspacing=0.3, borderpad=0.3)


def compact_legend(fig, handles):
    """
        copy of trace_energy_prices.compact_legend : legend under the axes with as many entries per row as the figure
        width allows, the rows being then balanced.

        Returns: the legend
    """
    n = len(handles)
    for ncol in range(n, 0, -1):
        legend = fig.legend(handles=handles, ncol=ncol, loc='outside lower center', **COMPACT_LEGEND)
        fig.canvas.draw()
        if legend.get_window_extent().width <= fig.bbox.width or ncol == 1:
            break
        legend.remove()
    rows = -(-n // ncol)    # ceil
    balanced = -(-n // rows)
    if balanced != ncol:
        legend.remove()
        legend = fig.legend(handles=handles, ncol=balanced, loc='outside lower center', **COMPACT_LEGEND)
    # with usetex, constrained_layout underestimates the depth of the xlabel and lets the legend bite into it
    fig.get_layout_engine().set(h_pad=0.15)
    return legend


def latex_safe(text):
    return str(text).replace("_", r"\_").replace("%", r"\%")


def carbon_zones(model_name="nobel-eu", model_file=ROOT / "test_models.json"):
    """
        zones of the nobel-eu nodes in their order of first appearance in node_country (as get_nobel_eu_zones of
        trace_energy_prices, so that the colors match map_topology.py), followed by the zones of CARBON_ZONE_OVERRIDE
    """
    zones = list(dict.fromkeys(json_parser(model_name, model_file)["node_country"].values()))
    return zones + [zone for zone in dict.fromkeys(CARBON_ZONE_OVERRIDE.values()) if zone not in zones]


def zone_colors(zones=None):
    """ one tab20 color per zone, same as trace_energy_prices.zone_colors : GB comes 20th, after the 19 price zones, and takes the last tab20 color """
    zones = carbon_zones() if zones is None else zones
    return {zone: plt.cm.tab20.colors[index % len(plt.cm.tab20.colors)] for index, zone in enumerate(zones)}


def eta_colors(eta_list):
    """ eta is ordered, so one single hue : the darker the green, the heavier the carbon intensity in the signal """
    return {eta: plt.cm.Greens(0.35 + 0.6 * (1 - eta)) for eta in eta_list}


def W_styles(W_list):
    """
        dashed grays for the static baselines and solid viridis for the dynamic model. simulations.plot_cost_per_slot runs
        viridis over both groups, which gave the myopic static the color of W=1 : fine on a time series, confusing on the trade-off curves
    """
    dynamic_W = [W for W in W_list if W > 0]
    dynamic_colors = plt.cm.viridis(np.linspace(0.15, 0.75, max(len(dynamic_W), 1)))
    static_colors = {-2: '0.8', 0: '0.25'}
    return {W: dict(color=static_colors[W], linestyle='--') if W <= 0 else dict(color=dynamic_colors[dynamic_W.index(W)], linestyle='-') for W in W_list}


def save_figure(fig, figname, subdir="simulation"):
    """ SVG in figures/<subdir>/, the notebook keeps the rendered figure itself """
    (FIGURES_DIR / subdir).mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / subdir / f"{figname}.svg", format="svg")


def read_csv(path):
    """ same CSV format as the price files of ../data """
    return pd.read_csv(path, sep=",", decimal=".", encoding="utf-8-sig", index_col="datetime", parse_dates=True)


# -------------------------------------------------------------------------------------------------------------------
# data checks : time grid and homogeneity coefficient
# -------------------------------------------------------------------------------------------------------------------

def native_resolution(df):
    """
        Share of the hours whose four quarter-hours don't all hold the same value, per column : 1 for a signal published
        every 15 minutes, 0 for an hourly one held over the quarter-hours (the forward fill of data_engine.fetch_energy_prices)
    """
    return df.groupby(df.index.floor("h")).nunique().gt(1).mean()


def node_signals(model_name, prices_csv, carbon_csv, N, time_stride, offset, W_max=0):
    """
        Price and carbon intensity of every node over the time slots of a scenario (N + W_max slots, same slicing as the optimiser).\n
        Returns: (price, carbon), two DataFrames indexed by the datetime of the slots, one column per node
    """
    model = json_parser(model_name, MODEL_FILE)
    rows = slice(offset, offset + (N + W_max) * time_stride, time_stride)
    price, carbon = read_csv(ROOT / "data" / prices_csv).iloc[rows], read_csv(HERE / carbon_csv).iloc[rows]
    assert price.index.equals(carbon.index), "the price and the carbon intensity are not on the same time grid"
    return (pd.DataFrame({node: price[zone] for node, zone in model["node_country"].items()}),
            pd.DataFrame({node: carbon[CARBON_ZONE_OVERRIDE.get(node, zone)] for node, zone in model["node_country"].items()}))


def homogeneity_ratios(price, carbon):
    """
        Two candidate homogeneity coefficients (EUR/kgCO2eq) on the node signals of node_signals :
        - mean : ratio of the mean levels, both terms of the blended signal then have the same mean
        - dispersion : ratio of the spatial standard deviations, a price gap and a carbon gap between two nodes then weigh the same.
        It is the one that drives the placement, a constant added to every node changes nothing in the choice of the hosts\n
        Returns: dict of the two ratios, and the series of the dispersion ratio slot by slot
    """
    per_slot = price.std(axis=1) / carbon.std(axis=1)
    return {"mean": price.values.mean() / carbon.values.mean(), "dispersion": price.std(axis=1).mean() / carbon.std(axis=1).mean()}, per_slot


def plot_homogeneity(per_slot, ratios, homogeneity=HOMOGENEITY):
    fig, ax = new_figure(10, 4.5)
    ax.plot(per_slot.index, per_slot.values, color='tab:blue', linewidth=2, marker='o', markersize=5, label=r"$\sigma_{\mathrm{price}}(k) / \sigma_{\mathrm{CI}}(k)$")
    ax.axhline(ratios["dispersion"], color='tab:blue', linestyle=':', linewidth=1.5, label=rf"Mean dispersion ratio ({ratios['dispersion']:.3f})")
    ax.axhline(ratios["mean"], color='0.5', linestyle=':', linewidth=1.5, label=rf"Ratio of the means ({ratios['mean']:.3f})")
    ax.axhline(homogeneity, color='k', linewidth=1.5, label=rf"Chosen coefficient ({homogeneity})")
    ax.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter("%H:%M"))
    ax.set_xlabel(r"Time (UTC)")
    ax.set_ylabel(r"EUR/kgCO$_2$eq")
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.4)
    compact_legend(fig, ax.get_legend_handles_labels()[0])
    save_figure(fig, "homogeneity_coefficient")
    return fig


# -------------------------------------------------------------------------------------------------------------------
# simulations
# -------------------------------------------------------------------------------------------------------------------

def run_case(model_name, W, eta, N, time_stride, offset, prices_csv, carbon_csv, homogeneity=HOMOGENEITY):
    """
        Runs one (W, eta) on the scenario.\n
        Returns: dict with the scenario, the blended cost, the electricity bill (EUR) and the emissions (kgCO2eq) per time slot, the placements and the solver statistics
    """
    model = json_parser(model_name, MODEL_FILE)
    network_mapping = NetworkMapping(model, W=W, S=1, N=N, time_stride=time_stride, offset=offset, prices_csv=prices_csv,
                                     carbon_csv=carbon_csv, eta=eta, homogeneity=homogeneity, time_limit=TIME_LIMIT, relaxed=RELAXED)
    network_mapping.plot_graph = lambda *args, **kwargs: None   # as in simulations_bat.run_case : one svg per slot and per run, overwritten by the next run anyway
    if MIP_GAP is not None:
        network_mapping.gpmodel.Params.MIPGap = MIP_GAP
    start_time = time.time()
    network_mapping.run()
    duration = time.time() - start_time
    return {
        "model_name": model_name, "W": W, "eta": eta, "homogeneity": homogeneity, "N": N, "time_stride": time_stride,
        "offset": offset, "prices_csv": prices_csv, "carbon_csv": carbon_csv,
        "overall_cost": network_mapping.overall_cost,
        "cost_per_k": [cost["effective_cost"] for cost in network_mapping.cost],
        "bill_per_k": [cost["electricity_bill"] for cost in network_mapping.cost],
        "emissions_per_k": [cost["emissions"] for cost in network_mapping.cost],
        "energy_cost_per_k": [cost["energy_cost"] for cost in network_mapping.cost],
        "migration_cost_per_k": [cost.get("migration_cost", 0) for cost in network_mapping.cost],
        "migrations": list(network_mapping.migrations),
        "placement": list(network_mapping.placement),
        "mip_gaps": list(network_mapping.mip_gaps),
        "statuses": list(network_mapping.statuses),
        "optim_duration": duration / N,     # average optimization duration per time slot, as in simulations.py
        "time_limit": TIME_LIMIT, "mip_gap": MIP_GAP, "relaxed": RELAXED,
    }


def run_eta_campaign(model_name, W_list, eta_list, N, time_stride, offset, prices_csv, carbon_csv, results_name, homogeneity=HOMOGENEITY):
    """
        Runs every (eta, W) of the scenario that is not in results/<results_name>.pkl yet, and appends it there as soon as
        it ends. The console output of the optimizer goes to results/<results_name>_console.txt (one line per time slot
        and per run would drown the notebook), only one line per run is printed.\n
        Returns: the list of the results of the scenario, see run_case
    """
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    results_file = RESULTS_DIR / f"{results_name}.pkl"
    results = pickle.load(open(results_file, "rb")) if results_file.exists() else []
    scenario = {"model_name": model_name, "N": N, "time_stride": time_stride, "offset": offset, "prices_csv": prices_csv, "carbon_csv": carbon_csv, "homogeneity": homogeneity}
    same_scenario = lambda result: all(result[key] == value for key, value in scenario.items())
    done = {(result["eta"], result["W"]) for result in results if same_scenario(result)}
    # W by W rather than eta by eta : the cheap models (static, W=1) are done for every eta before the long ones start.
    # W=-2 at eta=1 only, see BASELINES
    grid = [(eta, W) for W in W_list for eta in eta_list if W != -2 or eta == 1]
    todo = [run for run in grid if run not in done]
    print(f"{len(grid) - len(todo)} of the {len(grid)} runs already in {results_file.name}, {len(todo)} to go")

    with open(RESULTS_DIR / f"{results_name}_console.txt", "a") as console:
        for index, (eta, W) in enumerate(todo):
            print(f"[{index + 1}/{len(todo)}] eta={eta}, {W_text_label(W)} ...", end=" ", flush=True)
            with contextlib.redirect_stdout(console):
                print(f"\n===== eta={eta}, W={W}")
                result = run_case(model_name, W, eta, N, time_stride, offset, prices_csv, carbon_csv, homogeneity)
            results.append(result)
            with open(results_file, "wb") as file:
                pickle.dump(results, file)
            print(f"bill {sum(result['bill_per_k']):.4f} EUR, emissions {sum(result['emissions_per_k']):.3f} kgCO2eq, "
                  f"{sum(result['migrations'])} migrations, {result['optim_duration']:.1f} s/slot, worst MIP gap {100 * max(result['mip_gaps']):.2f} %")
    return [result for result in results if same_scenario(result) and result["eta"] in eta_list and result["W"] in W_list]


def results_table(results):
    """ one row per (eta, W), with the bill and the emissions relative to the price-only run (eta=1) of the same model when it is there """
    rows = [{
        "eta": result["eta"], "W": result["W"], "model": W_text_label(result["W"]),
        "bill (EUR)": sum(result["bill_per_k"]),
        "emissions (kgCO2eq)": sum(result["emissions_per_k"]),
        "blended cost (EUR eq.)": result["overall_cost"],
        "migrations": sum(result["migrations"]),
        "worst MIP gap (%)": 100 * max(result["mip_gaps"]),
        "s per slot": result["optim_duration"],
    } for result in sorted(results, key=lambda result: (-result["eta"], result["W"]))]
    df = pd.DataFrame(rows)
    reference = df[df["eta"] == 1].set_index("W")
    df["bill vs eta=1 (%)"] = 100 * (df["bill (EUR)"] / df["W"].map(reference["bill (EUR)"]) - 1)
    df["emissions vs eta=1 (%)"] = 100 * (df["emissions (kgCO2eq)"] / df["W"].map(reference["emissions (kgCO2eq)"]) - 1)
    return df


def rho_of(model_name):
    """ load factor of a model of load_models.json : CPU asked by the VNFs over the CPU of the servers (the access VNFs ask for none), as in the descriptions of the file """
    model = json_parser(model_name, MODEL_FILE)
    return sum(model["computing_requirements"].values()) / sum(model["computing_availability"].values())


def rho_label(model_name):
    return f"{rho_of(model_name):.0%}"


def run_rho_campaign(model_names, W_list, eta_list, N, time_stride, offset, prices_csv, carbon_csv, results_name, homogeneity=HOMOGENEITY):
    """
        run_eta_campaign for every model, from the lightest load to the heaviest so that the cheap scenarios are done
        first. All of them go to the same results file, the model name tells them apart.\n
        Returns: {model_name: results of the model}, in increasing rho
    """
    results_by_model = {}
    for model_name in sorted(model_names, key=rho_of):
        print(f"----- {model_name} (rho = {rho_label(model_name)})")
        results_by_model[model_name] = run_eta_campaign(model_name, W_list, eta_list, N, time_stride, offset, prices_csv, carbon_csv, results_name, homogeneity)
    return results_by_model


def rho_summary(results_by_model, W=1, baseline=0):
    """
        one row per eta, one column group per rho : the bill and the emissions of W relative to its price-only run (eta=1),
        its gain over the static baseline on the blended cost, and its number of migrations
    """
    columns = {}
    for model_name, results in results_by_model.items():
        reference = get_result(results, 1, W)
        for eta in sorted_keys(results)[0]:
            result = get_result(results, eta, W)
            columns.setdefault((rho_label(model_name), "bill vs eta=1 (%)"), {})[eta] = 100 * (sum(result["bill_per_k"]) / sum(reference["bill_per_k"]) - 1)
            columns.setdefault((rho_label(model_name), "emissions vs eta=1 (%)"), {})[eta] = 100 * (sum(result["emissions_per_k"]) / sum(reference["emissions_per_k"]) - 1)
            columns.setdefault((rho_label(model_name), f"gain over {W_text_label(baseline)} (%)"), {})[eta] = 100 * (1 - result["overall_cost"] / get_result(results, eta, baseline)["overall_cost"])
            columns.setdefault((rho_label(model_name), "migrations"), {})[eta] = sum(result["migrations"])
    df = pd.DataFrame(columns)
    df.index.name = "eta"
    return df


def get_result(results, eta, W):
    return next(result for result in results if result["eta"] == eta and result["W"] == W)


def sorted_keys(results):
    """ the eta's (decreasing : from the price-only case to the carbon-only one) and the W's of the results """
    return sorted({result["eta"] for result in results}, reverse=True), sorted({result["W"] for result in results})


def time_ticks(results, prices_csv):
    """ "%H:%M" labels of the time slots, read from the price CSV like simulations.get_time_index """
    result = results[0]
    index = read_csv(ROOT / "data" / prices_csv).index[result["offset"] : result["offset"] + result["N"] * result["time_stride"] : result["time_stride"]]
    return [t.strftime("%H:%M") for t in index]


def plot_tradeoff(results, figname="tradeoff"):
    """
        Emissions against electricity bill of the whole lifecycle, one curve per model going through the eta's : the
        price-only run (eta=1) is the cheapest end of each curve, the carbon-only run (eta=0) its cleanest end
    """
    eta_list, W_list = sorted_keys(results)
    W_list = curve_W(W_list)
    styles = W_styles(W_list)
    fig, ax = new_figure(10, 7)
    for W in W_list:
        points = [get_result(results, eta, W) for eta in eta_list]
        bills = [sum(result["bill_per_k"]) for result in points]
        emissions = [sum(result["emissions_per_k"]) for result in points]
        ax.plot(bills, emissions, marker='o', markersize=8, linewidth=2, label=W_label(W), **styles[W])
        if W == min(w for w in W_list if w > 0):     # the eta's written next to one single curve, the others follow the same order
            for index, (eta, bill, emission) in enumerate(zip(eta_list, bills, emissions)):
                # alternately above and below the points, two neighbouring eta's can land on almost the same point
                ax.annotate(rf"$\eta={eta:g}$", (bill, emission), textcoords="offset points", xytext=(8, 6) if index % 2 == 0 else (8, -22))
    handles = ax.get_legend_handles_labels()[0]
    if 0 in W_list:     # the two ends of the DBM curve, the best fixed placement for the price and for the carbon
        total = lambda result: (sum(result["bill_per_k"]), sum(result["emissions_per_k"]))
        mark_static_ends(ax, {label: total(baseline_result(results, label)) for label in STATIC_MARKERS}, styles[0]["color"])
        handles += static_handles(styles[0]["color"])
    ax.set_xlabel(r"Electricity bill (EUR)")
    ax.set_ylabel(r"Emissions (kgCO$_2$eq)")
    ax.grid(alpha=0.4)
    compact_legend(fig, handles)
    save_figure(fig, figname)
    return fig


def plot_bill_emissions_vs_eta(results, figname="bill_emissions_vs_eta"):
    """ two side by side panels instead of a twin axis : the bill and the emissions of every model as a function of eta """
    eta_list, W_list = sorted_keys(results)
    W_list = curve_W(W_list)
    styles = W_styles(W_list)
    fig, axes = new_figure(14, 5.5, 1, 2)
    for ax, key, ylabel in zip(axes, ("bill_per_k", "emissions_per_k"), (r"Electricity bill (EUR)", r"Emissions (kgCO$_2$eq)")):
        for W in W_list:
            ax.plot(eta_list, [sum(get_result(results, eta, W)[key]) for eta in eta_list], marker='o', markersize=7, linewidth=2, label=W_label(W), **styles[W])
        if 0 in W_list:
            mark_static_ends(ax, {label: (BASELINES[label][1], sum(baseline_result(results, label)[key])) for label in STATIC_MARKERS}, styles[0]["color"])
        ax.set_xticks(eta_list)
        ax.set_xlabel(r"$\eta$ (weight of the price)")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.4)
    compact_legend(fig, axes[0].get_legend_handles_labels()[0] + (static_handles(styles[0]["color"]) if 0 in W_list else []))
    save_figure(fig, figname)
    return fig


def plot_gain_vs_eta(results, baseline=0, figname="gain_vs_eta"):
    """ relative saving of the dynamic model over a static baseline on the objective it minimizes (the blended cost), for every eta """
    eta_list, W_list = sorted_keys(results)
    dynamic_W = [W for W in W_list if W > 0]
    styles = W_styles(W_list)
    fig, ax = new_figure(10, 5.5)
    width = 0.8 / len(dynamic_W)
    for j, W in enumerate(dynamic_W):
        gains = [100 * (1 - get_result(results, eta, W)["overall_cost"] / get_result(results, eta, baseline)["overall_cost"]) for eta in eta_list]
        ax.bar(np.arange(len(eta_list)) + (j - (len(dynamic_W) - 1) / 2) * width, gains, width=width * 0.92, color=styles[W]["color"], label=W_label(W))
    ax.axhline(0, color='k', linewidth=0.8)
    ax.set_xticks(range(len(eta_list)))
    ax.set_xticklabels(eta_ticklabels(eta_list, static=baseline == 0))
    ax.set_ylabel(rf"Gain over {W_short_label(baseline)} (\%)")
    ax.grid(axis='y', alpha=0.4)
    ax.legend()
    save_figure(fig, figname)
    return fig


def plot_cost_per_slot(results, prices_csv, key="cost_per_k", ylabel=r"Blended cost at time slot $k$ (EUR eq.)", figname="cost_per_slot"):
    """ the cost per time slot of simulations.plot_cost_per_slot, one panel per eta (the scales differ too much to share an axis) """
    eta_list, W_list = sorted_keys(results)
    W_list = curve_W(W_list)
    styles = W_styles(W_list)
    ticks = time_ticks(results, prices_csv)
    ncols = 3
    nrows = -(-(len(eta_list) + 1) // ncols)    # one free cell left for the legend
    fig, axes = new_figure(16, 4.6 * nrows, nrows, ncols, sharex=True)
    axes = axes.flatten()
    for ax, eta in zip(axes, eta_list):
        for W in W_list:
            ax.plot(range(len(ticks)), get_result(results, eta, W)[key], linewidth=1.8, label=W_label(W), **styles[W])
        ax.set_title(rf"$\eta={eta:g}$" + (f" (DBM = {static_name(eta)})" if eta in (0, 1) and 0 in W_list else ""))
        ax.grid(alpha=0.4)
    step = 2 * DATE_TICK_STEP * max(1, len(ticks) // 24)     # one label every 2 h on 12 h, every 4 h on the whole day
    for ax in axes[:len(eta_list)]:
        ax.set_xticks(range(len(ticks))[::step])
        ax.set_xticklabels(ticks[::step], rotation=45, ha='right')
        ax.tick_params(labelbottom=True)
    for ax in axes[len(eta_list):]:
        ax.axis("off")
    axes[len(eta_list)].legend(handles=axes[0].get_legend_handles_labels()[0], loc='center')
    fig.supylabel(ylabel)
    fig.supxlabel(r"Time (UTC)")
    save_figure(fig, figname)
    return fig


def zone_shares(results, W, model_name):
    """
        Where the VNFs spend the lifecycle for every eta : share (%) of the VNF-slots hosted in each zone, the access VNFs
        left out since they are pinned. London and Glasgow are counted in GB (CARBON_ZONE_OVERRIDE), where they physically are.\n
        Returns: DataFrame, one row per zone, one column per eta
    """
    model = json_parser(model_name, MODEL_FILE)
    node_zone = {node: CARBON_ZONE_OVERRIDE.get(node, zone) for node, zone in model["node_country"].items()}
    shares = {}
    for eta in sorted_keys(results)[0]:
        counts = pd.Series([node_zone[node] for placement in get_result(results, eta, W)["placement"] for vnf, node in placement.items() if vnf not in model["access_nodes"]]).value_counts()
        shares[eta] = 100 * counts / counts.sum()
    return pd.DataFrame(shares).fillna(0)


def stack_zone_shares(ax, shares, colors):
    """ one stacked bar per eta (columns of shares), the zones in the fixed order of zone_colors so that the color follows the zone """
    eta_list = list(shares.columns)
    bottom = np.zeros(len(eta_list))
    for zone in [zone for zone in colors if zone in shares.index]:
        ax.bar(range(len(eta_list)), shares.loc[zone, eta_list], bottom=bottom, color=colors[zone], edgecolor='white', linewidth=1.5, width=0.7, label=latex_safe(zone))
        bottom += shares.loc[zone, eta_list].values
    ax.set_xticks(range(len(eta_list)))
    ax.set_xticklabels([rf"$\eta={eta:g}$" for eta in eta_list])
    ax.set_ylim(0, 100)


def plot_zone_occupancy(results, W, model_name, figname=None):
    fig, ax = new_figure(10, 6)
    shares = zone_shares(results, W, model_name)
    stack_zone_shares(ax, shares, zone_colors())
    if W == 0:
        ax.set_xticklabels(eta_ticklabels(shares.columns, static=True))
    ax.set_ylabel(r"Share of the VNF-slots (\%)")
    compact_legend(fig, ax.get_legend_handles_labels()[0])
    save_figure(fig, figname or f"zone_occupancy_W{W}")
    return fig


# -------------------------------------------------------------------------------------------------------------------
# figures across rho
# -------------------------------------------------------------------------------------------------------------------

def rho_colors(model_names):
    """ same as RHO_COLORS of simulations_bat_rho : one viridis color per rho, in increasing rho """
    return dict(zip(sorted(model_names, key=rho_of), plt.cm.viridis(np.linspace(0.05, 0.85, len(model_names)))))


def plot_rho_tradeoff_absolute(results_by_model, W=1, figname="tradeoff_rho"):
    """
        plot_tradeoff for every rho at once, in EUR and kgCO2eq : W in the colour of its rho, with DBMP and DBMCI (no DBM
        curve, as in plot_rho_tradeoff). The bill and the emissions grow with the load, so the curves go from the bottom left
        (lightest load) to the top right, plot_rho_tradeoff gives their shapes side by side, relative to eta=1
    """
    colors = rho_colors(results_by_model)
    total = lambda result: (sum(result["bill_per_k"]), sum(result["emissions_per_k"]))
    fig, ax = new_figure(10, 7)
    for model_name, results in results_by_model.items():
        eta_list = sorted_keys(results)[0]
        ax.plot(*zip(*[total(get_result(results, eta, W)) for eta in eta_list]), marker='o', markersize=7, linewidth=2, color=colors[model_name])
        mark_static_ends(ax, {label: total(baseline_result(results, label)) for label in STATIC_MARKERS}, colors[model_name], size=11)
        # the rho written next to the price-only end of W, the cheapest point of each curve
        ax.annotate(rf"$\rho={latex_safe(rho_label(model_name))}$", total(get_result(results, 1, W)), textcoords="offset points", xytext=(-10, 4), ha='right', color=colors[model_name])
    ax.set_xlabel(r"Electricity bill (EUR)")
    ax.set_ylabel(r"Emissions (kgCO$_2$eq)")
    ax.grid(alpha=0.4)
    compact_legend(fig, [plt.Line2D([], [], color='k', linewidth=2, marker='o', label=W_label(W))] + static_handles())
    save_figure(fig, figname)
    return fig


def plot_rho_tradeoff(results_by_model, W=1, figname="tradeoff_rho_relative"):
    """
        the trade-off of plot_tradeoff for every rho at once : the bill grows with the load, so both axes are relative to
        the price-only run (eta=1) of the same rho, and every curve starts at (0, 0). plot_rho_tradeoff_absolute gives the same curves in EUR and kgCO2eq
    """
    colors = rho_colors(results_by_model)
    fig, ax = new_figure(10, 7)
    for index, (model_name, results) in enumerate(results_by_model.items()):
        eta_list = sorted_keys(results)[0]
        reference = get_result(results, 1, W)
        relative = lambda result: (100 * (sum(result["bill_per_k"]) / sum(reference["bill_per_k"]) - 1), 100 * (sum(result["emissions_per_k"]) / sum(reference["emissions_per_k"]) - 1))
        bills, emissions = zip(*[relative(get_result(results, eta, W)) for eta in eta_list])
        ax.plot(bills, emissions, marker='o', markersize=8, linewidth=2, color=colors[model_name], label=rf"$\rho={latex_safe(rho_label(model_name))}$")
        mark_static_ends(ax, {label: relative(baseline_result(results, label)) for label in STATIC_MARKERS}, colors[model_name], size=11)
        if index == 0:     # the eta's written along one single curve, the others follow the same order
            for position, (eta, bill, emission) in enumerate(zip(eta_list, bills, emissions)):
                ax.annotate(rf"$\eta={eta:g}$", (bill, emission), textcoords="offset points", xytext=(8, 6) if position % 2 == 0 else (8, -22))
    ax.axhline(0, color='k', linewidth=0.8)
    ax.axvline(0, color='k', linewidth=0.8)
    ax.set_xlabel(r"Electricity bill vs $\eta=1$ (\%)")
    ax.set_ylabel(r"Emissions vs $\eta=1$ (\%)")
    ax.grid(alpha=0.4)
    handles = ax.get_legend_handles_labels()[0][:len(results_by_model)]
    compact_legend(fig, handles + static_handles())
    save_figure(fig, figname)
    return fig


def plot_rho_gain_vs_eta(results_by_model, W=1, baseline=0, figname=None):
    """ plot_gain_vs_eta with one bar per rho instead of one per W """
    colors = rho_colors(results_by_model)
    eta_list = sorted_keys(next(iter(results_by_model.values())))[0]
    fig, ax = new_figure(12, 5.5)
    width = 0.8 / len(results_by_model)
    for j, (model_name, results) in enumerate(results_by_model.items()):
        gains = [100 * (1 - get_result(results, eta, W)["overall_cost"] / get_result(results, eta, baseline)["overall_cost"]) for eta in eta_list]
        ax.bar(np.arange(len(eta_list)) + (j - (len(results_by_model) - 1) / 2) * width, gains, width=width * 0.92, color=colors[model_name], label=rf"$\rho={latex_safe(rho_label(model_name))}$")
    ax.axhline(0, color='k', linewidth=0.8)
    ax.set_xticks(range(len(eta_list)))
    ax.set_xticklabels(eta_ticklabels(eta_list, static=baseline == 0))
    ax.set_ylabel(rf"Gain of {W_short_label(W)} over {W_short_label(baseline)} (\%)")
    ax.grid(axis='y', alpha=0.4)
    compact_legend(fig, ax.get_legend_handles_labels()[0])
    save_figure(fig, figname or f"gain_vs_eta_rho_{W_text_label(baseline).replace('/', '_')}")
    return fig


def plot_rho_zone_occupancy(results_by_model, W=1, figname="zone_occupancy_rho"):
    """ plot_zone_occupancy for every rho, side by side : the more VNFs, the more servers, and the dirtier the last ones """
    colors = zone_colors()
    fig, axes = new_figure(18, 6.5, 1, len(results_by_model), sharey=True)
    handles = {}
    for ax, (model_name, results) in zip(np.atleast_1d(axes), results_by_model.items()):
        shares = zone_shares(results, W, model_name)
        stack_zone_shares(ax, shares, colors)
        ax.set_xticklabels([f"{eta:g}" for eta in shares.columns])     # the eta= of every tick would not fit in a quarter of the width
        ax.set_xlabel(r"$\eta$")
        ax.set_title(rf"$\rho={latex_safe(rho_label(model_name))}$")
        handles.update(zip(ax.get_legend_handles_labels()[1], ax.get_legend_handles_labels()[0]))
    np.atleast_1d(axes)[0].set_ylabel(r"Share of the VNF-slots (\%)")
    order = [latex_safe(zone) for zone in colors]
    compact_legend(fig, [handles[label] for label in order if label in handles])
    save_figure(fig, figname)
    return fig


# -------------------------------------------------------------------------------------------------------------------
# static baselines, price side and carbon side
# -------------------------------------------------------------------------------------------------------------------

def baseline_result(results, label):
    W, eta = BASELINES[label]
    return get_result(results, eta, W)


def baseline_runs(results, W=1):
    """ the static baselines of BASELINES, then W at every eta (decreasing) : {text label: result} """
    runs = {label: baseline_result(results, label) for label in BASELINES}
    runs.update({f"W={W} eta={eta:g}": get_result(results, eta, W) for eta in sorted_keys(results)[0]})
    return runs


def baselines_table(results_by_model, W=1):
    """
        bill and emissions of every static baseline and of W at every eta, relative to DBMP of the same rho (%), and the
        bill and emissions reductions against YMP / YMCI (%, > 0 = less) : the yearly mean price and emission factor of
        Europe applied to the energy of the YMP / YMCI placement. One row per (rho, run)
    """
    rows = []
    for model_name, results in results_by_model.items():
        dbmp, yearly = baseline_result(results, "DBMP"), baseline_result(results, "YMP/YMCI")
        for label, result in baseline_runs(results, W).items():
            bill, emissions = sum(result["bill_per_k"]), sum(result["emissions_per_k"])
            rows.append({"rho": rho_label(model_name), "run": label, "bill (EUR)": bill, "emissions (kgCO2eq)": emissions,
                         "bill vs DBMP (%)": 100 * (bill / sum(dbmp["bill_per_k"]) - 1),
                         "emissions vs DBMP (%)": 100 * (emissions / sum(dbmp["emissions_per_k"]) - 1),
                         "reduction vs YMP (%)": 100 * (1 - bill / sum(yearly["bill_per_k"])),
                         "reduction vs YMCI (%)": 100 * (1 - emissions / sum(yearly["emissions_per_k"])),
                         "migrations": sum(result["migrations"])})
    return pd.DataFrame(rows).set_index(["rho", "run"])


def plot_baselines(results_by_model, W=1, figname="baselines_rho"):
    """
        simulation_bat_rho.plot_batch_baselines on the individual day : bill and emissions of every static baseline, price
        side and carbon side, and of W at every eta (one single hue, darker = more carbon), relative to DBMP of the same rho.
        One group of bars per rho, two panels rather than a twin axis
    """
    table = baselines_table(results_by_model, W)
    eta_list = sorted_keys(next(iter(results_by_model.values())))[0]
    series = {label: (BASELINE_COLORS[label], BASELINE_TEX[label]) for label in BASELINE_COLORS if label != "DBMP"}     # DBMP is the reference
    series.update({f"W={W} eta={eta:g}": (color, rf"{W_short_label(W)}, $\eta={eta:g}$") for eta, color in eta_colors(eta_list).items()})
    rhos = [rho_label(model_name) for model_name in results_by_model]
    fig, axes = new_figure(16, 6.5, 1, 2)
    width = 0.84 / len(series)
    for ax, column, ylabel in zip(axes, ("bill vs DBMP (%)", "emissions vs DBMP (%)"), (r"Electricity bill vs DBMP (\%)", r"Emissions vs DBMP (\%)")):
        for j, (label, (color, tex)) in enumerate(series.items()):
            values = [table.loc[(rho, label), column] for rho in rhos]
            ax.bar(np.arange(len(rhos)) + (j - (len(series) - 1) / 2) * width, values, width=width * 0.92, color=color, label=tex)
        ax.axhline(0, color='k', linewidth=0.8)
        ax.set_xticks(range(len(rhos)))
        ax.set_xticklabels([rf"$\rho={latex_safe(rho)}$" for rho in rhos])
        ax.set_ylabel(ylabel)
        ax.grid(axis='y', alpha=0.4)
    compact_legend(fig, axes[0].get_legend_handles_labels()[0])
    save_figure(fig, figname)
    return fig


def plot_reduction_vs_yearly(results_by_model, W=1, figname="reduction_vs_ymp_ymci_rho"):
    """
        simulation_bat_rho.plot_batch_vs_yearly_rho on the individual day : bill reduction against YMP and emissions
        reduction against YMCI as a function of rho, one curve per eta of W (one single hue, darker = more carbon), and the
        two statics DBMP and DBMCI dashed. Two panels rather than a twin axis
    """
    table = baselines_table(results_by_model, W)
    rhos = [rho_label(model_name) for model_name in results_by_model]
    eta_list = sorted_keys(next(iter(results_by_model.values())))[0]
    x = np.arange(len(rhos))
    fig, axes = new_figure(16, 7.5, 1, 2)
    for ax, column, ylabel in zip(axes, ("reduction vs YMP (%)", "reduction vs YMCI (%)"), (r"Bill reduction vs YMP (\%)", r"Emissions reduction vs YMCI (\%)")):
        values = table[column].unstack("run")
        for eta, color in eta_colors(eta_list).items():
            ax.plot(x, values.loc[rhos, f"W={W} eta={eta:g}"].values, marker='o', markersize=8, linewidth=2, color=color, label=rf"{W_short_label(W)}, $\eta={eta:g}$")
        for label, marker in STATIC_MARKERS.items():
            ax.plot(x, values.loc[rhos, label].values, marker=marker, markersize=9, linewidth=1.8, linestyle='--', color=BASELINE_COLORS[label], label=BASELINE_TEX[label])
        ax.set_xticks(x)
        ax.set_xticklabels([rf"$\rho={latex_safe(rho)}$" for rho in rhos])
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.4)
    compact_legend(fig, axes[0].get_legend_handles_labels()[0])
    save_figure(fig, figname)
    return fig


if __name__ == "__main__":
    # the individual day : 2025-06-30, the day of the rho batch with the most spatio-temporal variability of the carbon
    # intensity, and gains above the mean of the batch without being an outlier (see simulation_eta.ipynb). The whole day,
    # 48 slots of 30 min from 00:00 UTC, on the price and carbon CSVs of the batch. W=1 against the static baselines of BASELINES.
    # The previous individual scenario (2025-11-03, 24 slots from 09:00 UTC) is in results/individual_eta.pkl
    model_name = "nobel-eu-8SFC"
    W_list = [-2, 0, 1]
    eta_list = [1, 0.75, 0.5, 0.25, 0]
    N = 48
    time_stride = 2
    offset = 3840  # 2025-06-30 00:00 UTC in energy_prices_batch_rho_sparse.csv
    prices_csv = "energy_prices_batch_rho_sparse.csv"
    carbon_csv = "batch_data/carbon_intensity_consumption.csv"
    results_name = "individual_2025-06-30"

    results = run_eta_campaign(model_name, W_list, eta_list, N, time_stride, offset, prices_csv, carbon_csv, results_name=results_name)
    print(results_table(results).round(3).to_string())

    # the same scenario at the four load factors of simulations_bat_rho
    model_names = ["nobel-eu-8SFC", "nobel-eu-18SFC", "nobel-eu-37SFC", "nobel-eu-56SFC"]
    results_by_model = run_rho_campaign(model_names, W_list, eta_list, N, time_stride, offset, prices_csv, carbon_csv, results_name=results_name)
    print(rho_summary(results_by_model).round(1).to_string())
    print(baselines_table(results_by_model).round(2).to_string())
