"""
    The individual scenario of simulation.py for the windows W = 2, 3, 4 against W = 1 and the static baseline DBM (DBMP at
    eta=1, DBMCI at eta=0) : same
    model, same day and same four load factors rho, for eta in {1, 0.5, 0} only. The figures and tables are made to be
    called from simulation_W.ipynb, and are also saved as SVG in figures/simulation_W/.

    The windows W >= 2 are solved with the relaxed model (integrality on the applied time step only, as optim_relaxed.py in
    the price-only simulations), warm started from the previous placement, and the first slot from the W=1 solution of the
    same slot : the exact model stalls at the root node of Gurobi from W = 3 at rho = 50 % (gaps up to 77 % after 300 s,
    as after 1800 s). For W = 1 both models are the same, so the runs W <= 1 are taken from results/individual_eta.pkl
    instead of being solved again.

    The results go to results/individual_W_relaxed.pkl. results/individual_W.pkl keeps the exact runs W = 2..4 whose
    worst MIP gap is below 1 % (results/individual_W_full.pkl all of them, W = 5 included).

    Created on December 5th, 2026 by Enzo Henry
"""

import pickle

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import simulation
from optimiser import json_parser, P_IDLE, P_MAX, FIX_MIGRATION_ENERGY, MIGRATION_DURATION
from simulation import (RESULTS_DIR, MODEL_FILE, run_rho_campaign, rho_summary, results_table, rho_of, rho_label, rho_colors,
                        get_result, sorted_keys, latex_safe, new_figure, compact_legend, save_figure, time_ticks, W_label,
                        W_short_label, W_text_label, W_styles, DATE_TICK_STEP, static_name, mark_static_ends, static_handles, baseline_result, STATIC_MARKERS)

MODEL_NAMES = ["nobel-eu-8SFC", "nobel-eu-18SFC", "nobel-eu-37SFC", "nobel-eu-56SFC"]
W_LIST = [0, 1, 2, 3, 4]    # in the order of the figures : the static baseline, then the windows in increasing order
ETA_LIST = [1, 0.5, 0]
SUBDIR = "simulation_W"


# -------------------------------------------------------------------------------------------------------------------
# energy and effective carbon intensity
# -------------------------------------------------------------------------------------------------------------------

def energy_per_k(result):
    """
        Energy (MWh) consumed at every slot, migrations included, recomputed from the placements with the power model of
        optimiser.slot_costs : the results only store its price and its emissions. Weighting it by the carbon intensity of
        the nodes gives back emissions_per_k to machine precision.\n
        Returns: list of N floats
    """
    model = json_parser(result["model_name"], MODEL_FILE)
    requirements, availability = model["computing_requirements"], model["computing_availability"]
    W_to_MWh = 900 * result["time_stride"] / 3600 / 1e6
    J_to_MWh = 1 / 3600 / 1e6
    energy = []
    for k, placement in enumerate(result["placement"]):
        load = {}
        for vnf, node in placement.items():
            load[node] = load.get(node, 0) + requirements[vnf]
        slot = sum(P_IDLE + (P_MAX - P_IDLE) * cpu / availability[node] for node, cpu in load.items()) * W_to_MWh
        if k > 0 and result["W"] > 0:     # the static baselines never migrate
            migrated = sum(result["placement"][k - 1][vnf] != node for vnf, node in placement.items())
            slot += migrated * (2 * FIX_MIGRATION_ENERGY + P_IDLE * MIGRATION_DURATION) * J_to_MWh
        energy.append(slot)
    return energy


def carbon_intensity(result):
    """ effective carbon intensity of the electricity used over the lifecycle, in gCO2eq/kWh (= kgCO2eq/MWh) """
    return sum(result["emissions_per_k"]) / sum(energy_per_k(result))


METRICS = {
    "bill": (lambda result: sum(result["bill_per_k"]), "bill (EUR)"),
    "emissions": (lambda result: sum(result["emissions_per_k"]), "emissions (kgCO2eq)"),
    "carbon intensity": (carbon_intensity, "carbon intensity (gCO2eq/kWh)"),
    "blended cost": (lambda result: result["overall_cost"], "blended cost (EUR eq.)"),
}


# -------------------------------------------------------------------------------------------------------------------
# tables
# -------------------------------------------------------------------------------------------------------------------

def metric_table(results_by_model, metric):
    """ one row per (rho, eta), one column per model in the order of W_LIST """
    function = METRICS[metric][0]
    rows = {(rho_label(model_name), eta): {W_text_label(W): function(get_result(results, eta, W)) for W in W_LIST}
            for model_name, results in results_by_model.items() for eta in ETA_LIST}
    df = pd.DataFrame(rows).T
    df.index.names = ["rho", "eta"]
    return df


def change_vs_W1_table(results_by_model, metric):
    """ metric_table of the windows W = 2..4 relative to W = 1 (%) """
    df = metric_table(results_by_model, metric)
    return 100 * (df[[W_text_label(W) for W in W_LIST if W > 1]].div(df[W_text_label(1)], axis=0) - 1)


def static_vs_dynamic_table(results_by_model, metric):
    """
        what the dynamic placement brings (W = 1 against DBM) next to what a longer window adds on top of it (the best and
        the worst of W = 2..4 against W = 1), in %
    """
    df = metric_table(results_by_model, metric)
    windows = change_vs_W1_table(results_by_model, metric)
    return pd.DataFrame({
        "W=1 vs DBM (%)": 100 * (df["W=1"] / df["DBM"] - 1),
        "best W=2..4 vs W=1 (%)": windows.min(axis=1),
        "worst W=2..4 vs W=1 (%)": windows.max(axis=1),
    })


def convergence_table(results_by_model):
    """ worst MIP gap (%) and mean solving time per slot (s) of every run """
    rows = {(rho_label(model_name), eta): {(quantity, W_text_label(W)): value
                                           for W in W_LIST
                                           for quantity, value in (("worst MIP gap (%)", 100 * max(get_result(results, eta, W)["mip_gaps"])),
                                                                   ("s per slot", get_result(results, eta, W)["optim_duration"]))}
            for model_name, results in results_by_model.items() for eta in ETA_LIST}
    df = pd.DataFrame(rows).T
    df.index.names = ["rho", "eta"]
    return df.sort_index(axis=1, level=0, sort_remaining=False)


# -------------------------------------------------------------------------------------------------------------------
# figures
# -------------------------------------------------------------------------------------------------------------------

def shade_static(ax, eta):
    """ gray band behind the static baselines (the first ticks), the dynamic models come after it. The static is named after the eta of the panel : DBMP, DBM or DBMCI """
    ax.axvspan(-0.5, sum(W <= 0 for W in W_LIST) - 0.5, color='0.92', zorder=0)
    ax.set_xlim(-0.5, len(W_LIST) - 0.5)
    ax.set_xticks(range(len(W_LIST)))
    ax.set_xticklabels([static_name(eta) if W == 0 else W_short_label(W) for W in W_LIST], rotation=30, ha='right')


def plot_metric_vs_W(results_by_model, metric, ylabel, figname, relative_to=None, sharey=True):
    """
        One panel per eta : the metric of every model, in the order of W_LIST (static baselines first, then the windows in
        increasing order), one line per rho. With relative_to (a W), the metric is in % of the one of that model
    """
    colors = rho_colors(results_by_model)
    function = METRICS[metric][0]
    fig, axes = new_figure(16, 5.8, 1, len(ETA_LIST), sharey=sharey)
    for ax, eta in zip(axes, ETA_LIST):
        for model_name, results in results_by_model.items():
            values = np.array([function(get_result(results, eta, W)) for W in W_LIST])
            if relative_to is not None:
                values = 100 * (values / function(get_result(results, eta, relative_to)) - 1)
            ax.plot(range(len(W_LIST)), values, marker='o', markersize=7, linewidth=2, color=colors[model_name], label=rf"$\rho={latex_safe(rho_label(model_name))}$")
        shade_static(ax, eta)
        ax.set_title(rf"$\eta={eta:g}$")
        ax.grid(alpha=0.4)
        if relative_to is not None:
            ax.axhline(0, color='k', linewidth=0.8)
    axes[0].set_ylabel(ylabel)
    compact_legend(fig, axes[0].get_legend_handles_labels()[0])
    save_figure(fig, figname, SUBDIR)
    return fig


def plot_carbon_intensity_vs_W(results_by_model, figname="W_carbon_intensity"):
    return plot_metric_vs_W(results_by_model, "carbon intensity", "Carbon intensity\n" r"(gCO$_2$eq/kWh)", figname)


def plot_gain_over_DBM_vs_W(results_by_model, figname="W_gain_over_DBM"):
    """ the objective of the optimizer (the blended cost) relative to the static of the same eta (DBMP at eta=1, DBMCI at eta=0) : negative = saving """
    return plot_metric_vs_W(results_by_model, "blended cost", r"Blended cost vs DBM (\%)", figname, relative_to=0)


def plot_change_vs_W1(results_by_model, metric="blended cost", ylabel=r"Blended cost vs $W=1$ (\%)", figname="W_change_vs_W1"):
    """ zoom on the windows : one panel per eta, one group of bars per rho, one bar per W = 2..4, relative to W = 1 """
    windows = [W for W in W_LIST if W > 1]
    styles = W_styles(W_LIST)
    table = change_vs_W1_table(results_by_model, metric)
    fig, axes = new_figure(16, 5.5, 1, len(ETA_LIST), sharey=True)
    width = 0.8 / len(windows)
    for ax, eta in zip(axes, ETA_LIST):
        for j, W in enumerate(windows):
            values = [table.loc[(rho_label(model_name), eta), W_text_label(W)] for model_name in results_by_model]
            ax.bar(np.arange(len(results_by_model)) + (j - (len(windows) - 1) / 2) * width, values, width=width * 0.92, color=styles[W]["color"], label=W_label(W))
        ax.axhline(0, color='k', linewidth=0.8)
        ax.set_xticks(range(len(results_by_model)))
        ax.set_xticklabels([latex_safe(rho_label(model_name)) for model_name in results_by_model])
        ax.set_xlabel(r"$\rho$")
        ax.set_title(rf"$\eta={eta:g}$")
        ax.grid(axis='y', alpha=0.4)
    axes[0].set_ylabel(ylabel)
    compact_legend(fig, axes[0].get_legend_handles_labels()[0])
    save_figure(fig, figname, SUBDIR)
    return fig


def plot_W_tradeoff(results_by_model, figname="W_tradeoff"):
    """ simulation.plot_tradeoff for every rho, one panel each : the curves of the windows lie on top of each other """
    styles = W_styles(W_LIST)
    fig, axes = new_figure(18, 5.5, 1, len(results_by_model))
    for ax, (model_name, results) in zip(axes, results_by_model.items()):
        for W in W_LIST:
            points = [get_result(results, eta, W) for eta in ETA_LIST]
            ax.plot([sum(result["bill_per_k"]) for result in points], [sum(result["emissions_per_k"]) for result in points],
                    marker='o', markersize=6, linewidth=1.8, label=W_label(W), **styles[W])
        total = lambda result: (sum(result["bill_per_k"]), sum(result["emissions_per_k"]))
        mark_static_ends(ax, {label: total(baseline_result(results, label)) for label in STATIC_MARKERS}, styles[0]["color"], size=11)
        ax.set_title(rf"$\rho={latex_safe(rho_label(model_name))}$")
        ax.set_xlabel(r"Electricity bill (EUR)")
        ax.grid(alpha=0.4)
    axes[0].set_ylabel(r"Emissions (kgCO$_2$eq)")
    compact_legend(fig, axes[0].get_legend_handles_labels()[0] + static_handles(styles[0]["color"]))
    save_figure(fig, figname, SUBDIR)
    return fig


def plot_emissions_per_slot(results, prices_csv, figname="W_emissions_per_slot"):
    """ emissions slot by slot of DBM (DBMP at eta=1, DBMCI at eta=0) and of every window, one panel per eta : the windows follow the same trajectory """
    models = [W for W in W_LIST if W >= 0]
    styles = W_styles(W_LIST)
    ticks = time_ticks(results, prices_csv)
    fig, axes = new_figure(16, 5.5, 1, len(ETA_LIST), sharey=True)
    for ax, eta in zip(axes, ETA_LIST):
        for W in models:
            ax.plot(range(len(ticks)), get_result(results, eta, W)["emissions_per_k"], linewidth=1.8, label=W_label(W), **styles[W])
        ax.set_xticks(range(len(ticks))[::2 * DATE_TICK_STEP])
        ax.set_xticklabels(ticks[::2 * DATE_TICK_STEP], rotation=45, ha='right')
        ax.set_title(rf"$\eta={eta:g}$" + (f" (DBM = {static_name(eta)})" if eta in (0, 1) else ""))
        ax.set_xlabel(r"Time (UTC)")
        ax.grid(alpha=0.4)
    axes[0].set_ylabel("Emissions per slot\n" r"(kgCO$_2$eq)")
    compact_legend(fig, axes[0].get_legend_handles_labels()[0])
    save_figure(fig, figname, SUBDIR)
    return fig


if __name__ == "__main__":
    N = 24
    time_stride = 2
    offset = 36    # 2025-11-03 09:00 UTC in energy_prices_2025-11-03.csv
    prices_csv = "energy_prices_2025-11-03.csv"
    carbon_csv = "individual_data/carbon_intensity_consumption.csv"
    results_name = "individual_W_relaxed"
    simulation.RELAXED = True   # MIP_GAP stays at Gurobi's default : at 1 % the warm start is already within the gap and no VNF ever migrates

    results_file = RESULTS_DIR / f"{results_name}.pkl"
    if not results_file.exists():
        previous = pickle.load(open(RESULTS_DIR / "individual_eta.pkl", "rb"))
        pickle.dump([result for result in previous if result["W"] <= 1 and result["eta"] in ETA_LIST], open(results_file, "wb"))

    results_by_model = run_rho_campaign(MODEL_NAMES, W_LIST, ETA_LIST, N, time_stride, offset, prices_csv, carbon_csv, results_name=results_name)
    for model_name, results in results_by_model.items():
        print(f"\n----- {model_name}")
        print(results_table(results).round(3).to_string())
    for W in [W for W in W_LIST if W >= 2]:
        print(f"\n----- W={W}")
        print(rho_summary(results_by_model, W=W).round(1).to_string())
