""" ABOUT THIS FILE.
    Temporary throwaway script : it only draws the distribution of the gain of the dynamic model over the static one,
    one histogram per W, all superimposed on the same figure. The gain is read from a batch pickle produced by
    simulations_bat.py and computed exactly the same way as in gain_table : \n
    $gain(W) = (C_{static} - C_W) / C_{static} * 100$ \n
    The bins are uniform between -5% and 15%, which also drops the few aberrant scenarios (a handful of runs where the
    static baseline collapses and the relative gain explodes). Nothing is saved, the figure is just shown.

    Created on September 11th, 2026 by Enzo Henry
"""

import matplotlib
matplotlib.use("macosx")    # native backend on my machine
import matplotlib.pyplot as plt
import numpy as np
import pickle
from pathlib import Path

plt.rcParams["text.usetex"] = True # to use LaTeX in the plots
plt.rcParams["font.family"] = "serif"

RESULTS_PKL = Path(__file__).resolve().parent / "simulations_bat" / "results" / "batch_nobel-eu-2025.pkl"
W_LIST = [1, 5, 9]  # the three dynamic models of the batch (W=0 is the static baseline the gain is computed against)
GAIN_MIN, GAIN_MAX = -5.0, 15.0  # range of the histogram, in percent : outside of it the values are aberrant
N_BINS = 20  # uniform bins of 1% over [GAIN_MIN, GAIN_MAX]


def gains_per_W(results, W_list = W_LIST):
    """
        {W: array of the gains of every scenario}, the gain being the relative saving with respect to the static
        run (W=0) of the very same scenario, matched by case_id
    """
    static_cost = {result["case_id"]: result["overall_cost"] for result in results if result["W"] == 0}
    gains = {}
    for W in w_list_present(results, W_list):
        gains[W] = np.array([
            100 * (static_cost[result["case_id"]] - result["overall_cost"]) / static_cost[result["case_id"]]
            for result in results if result["W"] == W and result["case_id"] in static_cost
        ])
    return gains


def w_list_present(results, W_list):
    """ the requested W that the pickle actually contains, so a batch run with other windows doesn't crash the script """
    available = {result["W"] for result in results}
    missing = [W for W in W_list if W not in available]
    if missing:
        print(f"/!\\ no result for W={missing} in this batch, I skip them (available : {sorted(available)})")
    return [W for W in W_list if W in available]


def plot_distributions(results, W_list = W_LIST, gain_min = GAIN_MIN, gain_max = GAIN_MAX, n_bins = N_BINS):
    """ draws the histogram of the gain of each W on a single figure, the bars of a same bin side by side """
    gains = gains_per_W(results, W_list)
    bins = np.linspace(gain_min, gain_max, n_bins + 1)

    kept, labels = [], []
    for W, gain in gains.items():
        inside = gain[(gain >= gain_min) & (gain <= gain_max)]
        print(f"W={W} : {len(inside)}/{len(gain)} scenarios inside [{gain_min:g}%, {gain_max:g}%], "
              f"mean {inside.mean():.2f}%, median {np.median(inside):.2f}%")
        kept.append(inside)
        labels.append(rf"$W={W}$ ({len(inside)} scenarios)")

    fig, ax = plt.subplots(figsize=(9, 5), constrained_layout=True)
    # a list of samples makes hist group the bars of a same bin side by side instead of stacking them on top of each other
    ax.hist(kept, bins=bins, edgecolor='k', linewidth=0.6, label=labels)

    ax.axvline(0, color='k', linewidth=0.8)  # the static model, i.e. a null gain
    ax.set_xlim(gain_min, gain_max)
    ax.set_xticks(np.linspace(gain_min, gain_max, 11))
    ax.set_xlabel(r"Gain over the static model (\%)")
    ax.set_ylabel(r"Number of scenarios")
    ax.set_title(r"Distribution of the gain of the dynamic model, per window size")
    ax.legend()
    ax.grid(axis='y')
    return fig


if __name__ == "__main__":
    with RESULTS_PKL.open("rb") as file:
        results = pickle.load(file)
    print(f"{len(results)} results loaded from '{RESULTS_PKL.name}'")
    plot_distributions(results)
    plt.show()
