"""
    Carbon-aware twin of simulations_bat_rho.py : the same (load factor, date) grid -- the four rho models of load_models.json,
    every 9th day of 2025 from 09:00 UTC for 24 slots of 30 min -- run for every eta of the blended signal
    eta * price + (1 - eta) * carbon_intensity * homogeneity with W=1, against the static baselines of the price batch
    (DBMP, YMP) and their carbon twins (DBMCI, YMCI), see RUNS.

    The prices are the ones of simulations_bat_rho (data/energy_prices_batch_rho_sparse.csv), read as they are. The carbon
    intensities of the same days are fetched from Electricity Maps into batch_data/, at the native resolution of the prices
    of each chunk (hourly until 2025-10-01, 15 min after) and put on the very same rows, so the offsets of the price CSV
    hold for both files.

    Every run is appended to results/batch_rho.pkl as soon as it ends, so an interrupted batch resumes where it stopped.
    The placements are stored as VNF-slots per zone only : the full placements of 2460 runs would weigh hundreds of MB.

    Created on November 26th, 2026 by Enzo Henry
"""

import contextlib
import pickle
import time
from collections import Counter

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
import requests

from optimiser import ROOT, HOMOGENEITY, CARBON_ZONE_OVERRIDE, json_parser
from fetch_carbon_data import ZONES, get_api_key, fetch_range, scalar_series, save_csv
from simulation import (HERE, MODEL_FILE, RESULTS_DIR, run_case, read_csv, rho_of, rho_label, rho_colors, W_short_label, zone_colors, stack_zone_shares, eta_colors,
                        eta_ticklabels, mark_static_ends, static_handles, STATIC_MARKERS, BASELINE_COLORS,
                        new_figure, compact_legend, latex_safe, save_figure)


# configuration of the batch, the same as simulations_bat_rho except for eta and W
MODEL_NAMES = ["nobel-eu-8SFC", "nobel-eu-18SFC", "nobel-eu-37SFC", "nobel-eu-56SFC"]   # the models simulations_bat_rho generated for RHO_LIST = [0.11, 0.25, 0.50, 0.75]
ETA_LIST = [1, 0.75, 0.5, 0.25, 0]
# the (W, eta) runs of every scenario. The static baselines of the price batch and their carbon twins are the static runs
# at eta=1 and eta=0 : DBMP / DBMCI (daily best mean
# price / carbon intensity, W=0) and YMP / YMCI (yearly mean, W=-2 : one single run, its uniform signal makes the placement
# independent of eta). W=0 also runs at the intermediate eta's : the best static placement for the blended signal, the
# reference the gain of W=1 is measured against at that eta. The myopic static at the intermediate eta's is not run
STATIC_RUNS = [(-2, 1)] + [(0, eta) for eta in ETA_LIST]
RUNS = STATIC_RUNS + [(1, eta) for eta in ETA_LIST]
STATIC_LABELS = {(0, 1): "DBMP", (0, 0): "DBMCI", (-2, 1): "YMP/YMCI"}
N = 24            # duration of every lifecycle, in time slots (12h)
HOUR = 9          # starting hour of every lifecycle, UTC
TIME_STRIDE = 2   # 2 * 15 minutes = 1 time slot per half hour
PRICES_CSV = "energy_prices_batch_rho_sparse.csv"   # written by simulations_bat_rho, NOT fetched again here
CARBON_CSV = "batch_data/carbon_intensity_consumption.csv"   # relative to Carbon-aware, as the optimiser expects it
RESULTS_NAME = "batch_rho"
MIN_STATIC_COST = 1e-3   # EUR, same as simulations_bat : days whose price-only static baseline costs less are rejected from the statistics

LOG = RESULTS_DIR / f"{RESULTS_NAME}_log.txt"           # one line per run, to follow the batch
CONSOLE = RESULTS_DIR / f"{RESULTS_NAME}_console.txt"   # the output of the optimizer itself


def run_label(W, eta):
    """ text name of a run : the static baselines by their acronyms, DBM for the best static of a blended signal, W=1 with its eta """
    if W == 1:
        return f"W=1 eta={eta:g}"
    return STATIC_LABELS.get((W, eta), f"DBM eta={eta:g}" if W == 0 else f"W={W} eta={eta:g}")


def print_out(x):
    """ same as in simulations_bat_rho : printed, and appended to the log of the batch """
    print(x, flush=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a", encoding="utf-8") as file:
        file.write(f"{x}\n")


# -------------------------------------------------------------------------------------------------------------------
# carbon data of the days of the price CSV
# -------------------------------------------------------------------------------------------------------------------

def chunks_of(df):
    """ the chunks of the sparse price CSV, as the lists of their rows : a new chunk starts wherever two rows are not 15 min apart """
    breaks = np.flatnonzero(np.diff(df.index.values) != np.timedelta64(15, "m")) + 1
    return np.split(df.index, breaks)


def ensure_carbon_csv(prices_df, carbon_csv=CARBON_CSV):
    """
        Fetches the consumption carbon intensity of every zone over every chunk of the price CSV, at the native resolution
        of the prices of that chunk : hourly if every zone holds its price over the four quarters of each hour (the
        day-ahead market time unit was 60 min until 2025-10-01), 15 min otherwise. The hourly values are then held over
        the four quarters, exactly like resample_days_to_grid does for the prices, so both files have the same rows.
        The API answers are cached in batch_data/raw, a second call only fetches what is missing.\n
        Returns: the carbon DataFrame, indexed like prices_df
    """
    path = HERE / carbon_csv
    session = requests.Session()
    session.headers["auth-token"] = get_api_key()
    raw_dir = path.parent / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    frames = []
    for rows in chunks_of(prices_df):
        chunk = prices_df.loc[rows]
        hourly = chunk.groupby(chunk.index.floor("h")).nunique().le(1).all().all()
        granularity = "hourly" if hourly else "15_minutes"
        start, end = rows[0], rows[-1] + pd.Timedelta(minutes=15)
        columns = {code: scalar_series(fetch_range(session, "carbon-intensity", zone, start, end, {"flowTraced": "true"}, granularity, raw_dir), "carbonIntensity")
                   for code, zone in ZONES.items()}
        frame = pd.DataFrame({code: series.reindex(rows, method="ffill") for code, series in columns.items()}, index=rows)
        missing = frame.columns[frame.isna().any()].tolist()
        assert not missing, f"no carbon intensity for {missing} over {start.date()} -> {end.date()}"
        frames.append(frame)
        print_out(f"carbon intensity of {start.date()} -> {end.date()} : {granularity}")

    df = pd.concat(frames)
    assert df.index.equals(prices_df.index), "the carbon CSV must hold the very rows of the price CSV, the offsets are row numbers"
    save_csv(df, path)
    print_out(f"{len(df)} rows over {len(frames)} chunks and {len(df.columns)} zones written in {path.relative_to(HERE)}")
    return df


# -------------------------------------------------------------------------------------------------------------------
# batch
# -------------------------------------------------------------------------------------------------------------------

def build_case_list(prices_df, model_names=MODEL_NAMES, duration=N, hour=HOUR):
    """
        the (rho, date) grid of simulations_bat_rho.build_case_list : every model on every day of the price CSV that holds
        duration + 1 contiguous slots from `hour`, the days that don't being dropped for every rho at once.\n
        Returns: cases = [{"model_name", "rho", "rho_label", "date", "date_label", "offset"}, ...], in increasing rho
    """
    usable = []
    for rows in chunks_of(prices_df):
        start = pd.Timestamp(f"{rows[0].date()} {hour:02d}:00", tz="UTC")
        if start not in rows:
            print_out(f"Day {rows[0].date()} dropped : {hour:02d}:00 UTC is not in the price CSV")
            continue
        offset = int(prices_df.index.get_loc(start))
        last = offset + (duration + 1) * TIME_STRIDE - 1      # + 1 slot for the window of W=1
        if last >= len(prices_df) or prices_df.index[last] - start != (last - offset) * pd.Timedelta(minutes=15):
            print_out(f"Day {rows[0].date()} dropped : not enough contiguous rows after {hour:02d}:00")
            continue
        usable.append((rows[0].date(), offset))

    cases = [{"model_name": model_name, "rho": rho_of(model_name), "rho_label": rho_label(model_name),
              "date": str(date), "date_label": date.strftime("%d/%m"), "offset": offset}
             for model_name in sorted(model_names, key=rho_of) for date, offset in usable]
    print_out(f"{len(model_names)} rho x {len(usable)} days = {len(cases)} scenarios, x {len(RUNS)} runs = {len(cases) * len(RUNS)} runs")
    return cases


def zone_slots(placement, model):
    """ VNF-slots hosted in each zone, the access VNFs left out (they are pinned) and London and Glasgow counted in GB, as in simulation.zone_shares """
    node_zone = {node: CARBON_ZONE_OVERRIDE.get(node, zone) for node, zone in model["node_country"].items()}
    return dict(Counter(node_zone[node] for slot in placement for vnf, node in slot.items() if vnf not in model["access_nodes"]))


def run_batch(cases, runs=RUNS, results_name=RESULTS_NAME, homogeneity=HOMOGENEITY):
    """
        runs every (scenario, W, eta) of runs that is not in results/<results_name>.pkl yet, scenario by scenario in the
        order of cases (so the light loads are done first), and saves after each run. A run that raises is logged and
        skipped, a single failing scenario must not throw away a batch that has been running for a day.\n
        Returns: the list of the results, see simulation.run_case (with "zone_slots" instead of "placement")
    """
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    results_file = RESULTS_DIR / f"{results_name}.pkl"
    results = pickle.load(open(results_file, "rb")) if results_file.exists() else []
    done = {(result["model_name"], result["offset"], result["eta"], result["W"]) for result in results}
    todo = [(case, W, eta) for case in cases for W, eta in runs if (case["model_name"], case["offset"], eta, W) not in done]
    print_out(f"{len(results)} runs already in {results_file.name}, {len(todo)} to go")

    models = {model_name: json_parser(model_name, MODEL_FILE) for model_name in {case["model_name"] for case in cases}}
    with open(CONSOLE, "a") as console:
        for index, (case, W, eta) in enumerate(todo):
            label = f"[{index + 1}/{len(todo)}] rho={case['rho_label']} {case['date']} {run_label(W, eta)}"
            start_time = time.time()
            try:
                with contextlib.redirect_stdout(console):
                    print(f"\n===== {label}")
                    result = run_case(case["model_name"], W, eta, N, TIME_STRIDE, case["offset"], PRICES_CSV, CARBON_CSV, homogeneity)
            except Exception as e:
                print_out(f"{label} : /!\\ dropped, the optimization raised : {e}")
                continue
            result["zone_slots"] = zone_slots(result.pop("placement"), models[case["model_name"]])
            result.update({key: case[key] for key in ("rho", "rho_label", "date", "date_label")})
            results.append(result)
            with open(results_file, "wb") as file:
                pickle.dump(results, file)
            print_out(f"{label} : bill {sum(result['bill_per_k']):.4f} EUR, emissions {sum(result['emissions_per_k']):.3f} kgCO2eq, "
                      f"{sum(result['migrations'])} migrations, worst MIP gap {100 * max(result['mip_gaps']):.2f} %, {time.time() - start_time:.0f} s")
    print_out(f"Batch finished, {len(results)} results in {results_file}")
    return results


# -------------------------------------------------------------------------------------------------------------------
# results
# -------------------------------------------------------------------------------------------------------------------

def results_frame(results):
    """ one row per run with its totals, the base of every statistic below """
    return pd.DataFrame([{
        "model_name": result["model_name"], "rho_label": result["rho_label"], "rho": result["rho"], "date": result["date"],
        "eta": result["eta"], "W": result["W"], "blended": result["overall_cost"],
        "bill": sum(result["bill_per_k"]), "emissions": sum(result["emissions_per_k"]), "migrations": sum(result["migrations"]),
    } for result in results])


def rejected_days(df, min_static_cost=MIN_STATIC_COST):
    """
        same rule as simulations_bat_rho.reject_negative_days : the days whose price-only static baseline (DBMP at eta=1)
        costs less than min_static_cost at any rho, for every rho at once. On those days of negative prices the relative
        changes of the bill divide by a number close to zero, or of the wrong sign
    """
    static = df[(df["W"] == 0) & (df["eta"] == 1)]
    return set(static.loc[static["blended"] < min_static_cost, "date"])


GAIN = "gain over DBM (%)"   # over the daily best mean static of the same eta : DBMP at eta=1, DBMCI at eta=0, the best static of the blended signal in between


def relative_frame(results, W=1):
    """
        for every (rho, date, eta) of W : its bill and emissions relative to its own price-only run (eta=1) of the same day,
        and its gain on the blended cost over the daily best mean static of the same eta (GAIN), the rejected days left out
    """
    df = results_frame(results)
    rejected = rejected_days(df)
    if rejected:
        print(f"days rejected from the statistics (price-only static cost < {MIN_STATIC_COST} EUR) : {sorted(rejected)}")
    df = df[~df["date"].isin(rejected)]
    keys = ["model_name", "date", "eta"]
    runs = df[df["W"] == W].set_index(keys)
    reference = df[(df["W"] == W) & (df["eta"] == 1)].set_index(["model_name", "date"])
    static = df[df["W"] == 0].set_index(keys)
    out = pd.DataFrame(index=runs.index)
    out["rho_label"] = runs["rho_label"]
    out["rho"] = runs["rho"]
    out["bill vs eta=1 (%)"] = 100 * (runs["bill"] / reference["bill"].reindex(runs.index.droplevel("eta")).values - 1)
    out["emissions vs eta=1 (%)"] = 100 * (runs["emissions"] / reference["emissions"].reindex(runs.index.droplevel("eta")).values - 1)
    out[GAIN] = 100 * (1 - runs["blended"] / static["blended"].reindex(runs.index))
    out["migrations"] = runs["migrations"]
    return out.reset_index()


def summary_table(results, W=1):
    """ mean and standard deviation over the days of relative_frame, one row per (rho, eta) """
    rel = relative_frame(results, W).sort_values(["rho", "eta"], ascending=[True, False])
    metrics = ["bill vs eta=1 (%)", "emissions vs eta=1 (%)", GAIN, "migrations"]
    print(f"days averaged per rho : {rel.groupby('rho_label', sort=False)['date'].nunique().to_dict()}")
    return rel.groupby(["rho_label", "eta"], sort=False)[metrics].agg(["mean", "std"])


def versus_reference(results, reference=(1, 1)):
    """
        bill and emissions of every run relative to the reference run (W, eta) of the same rho and day, in %, the rejected
        days left out. W=1 at eta=1 (the price-only dynamic model) by default, DBMP (0, 1) for the baselines figure.\n
        Returns: DataFrame, one row per run, with its "label" (see run_label)
    """
    df = results_frame(results)
    df = df[~df["date"].isin(rejected_days(df))]
    ref = df[(df["W"] == reference[0]) & (df["eta"] == reference[1])].set_index(["model_name", "date"])
    keys = pd.MultiIndex.from_frame(df[["model_name", "date"]])
    df["bill vs ref (%)"] = 100 * (df["bill"].values / ref["bill"].reindex(keys).values - 1)
    df["emissions vs ref (%)"] = 100 * (df["emissions"].values / ref["emissions"].reindex(keys).values - 1)
    df["label"] = [run_label(W, eta) for W, eta in zip(df["W"], df["eta"])]
    return df


def plot_batch_tradeoff(results, W=1, figname="batch_tradeoff_rho"):
    """
        simulation.plot_rho_tradeoff averaged over the days : mean bill and emissions of W relative to its price-only run of
        the same day. The two oracle statics, DBMP and DBMCI, are added as the ends any eta should be compared to : the best
        fixed placement for the price and for the carbon. YMP / YMCI
        is an accounting convention (flat tariff, yearly emission factor) rather than a physical outcome, so they stay out
    """
    df = versus_reference(results)
    model_names = list(dict.fromkeys(df.sort_values("rho")["model_name"]))
    colors = rho_colors(model_names)
    columns = ["bill vs ref (%)", "emissions vs ref (%)"]
    markers = STATIC_MARKERS
    fig, ax = new_figure(10, 7)
    for index, model_name in enumerate(model_names):
        runs = df[df["model_name"] == model_name]
        means = runs[runs["W"] == W].groupby("eta")[columns].mean().sort_index(ascending=False)
        ax.plot(means.iloc[:, 0], means.iloc[:, 1], marker='o', markersize=8, linewidth=2, color=colors[model_name], label=rf"$\rho={latex_safe(rho_label(model_name))}$")
        for label, marker in markers.items():
            point = runs[runs["label"] == label][columns].mean()
            ax.plot(*point, linestyle='none', marker=marker, markersize=11, markerfacecolor='none', markeredgewidth=2, color=colors[model_name])
        if index == 0:
            for position, (eta, (bill, emission)) in enumerate(means.iterrows()):
                ax.annotate(rf"$\eta={eta:g}$", (bill, emission), textcoords="offset points", xytext=(8, 6) if position % 2 == 0 else (8, -22))
    ax.axhline(0, color='k', linewidth=0.8)
    ax.axvline(0, color='k', linewidth=0.8)
    ax.set_xlabel(rf"Electricity bill vs {W_short_label(W)}, $\eta=1$ (\%)")     # means over the days
    ax.set_ylabel(rf"Emissions vs {W_short_label(W)}, $\eta=1$ (\%)")
    ax.grid(alpha=0.4)
    handles = ax.get_legend_handles_labels()[0][:len(model_names)]
    handles += [plt.Line2D([], [], linestyle='none', marker=marker, markersize=11, markerfacecolor='none', markeredgewidth=2, color='k', label=label) for label, marker in markers.items()]
    compact_legend(fig, handles)
    save_figure(fig, figname, "batch")
    return fig


# the runs of the baselines figure, in the fixed order of the categorical slots of the reference palette (validated on neighbours)
BASELINE_SERIES = {"YMP/YMCI": "#eb6834", "DBMCI": "#eda100", "W=1 eta=1": "#e87ba4", "W=1 eta=0.5": "#008300"}


def baselines_table(results):
    """ mean over the days of the bill and the emissions of every static baseline and of W=1, relative to DBMP of the same day, one row per rho """
    df = versus_reference(results, reference=(0, 1))
    df = df[df["label"].isin(list(BASELINE_SERIES) + ["DBMP"])]
    table = df.groupby(["rho", "rho_label", "label"])[["bill vs ref (%)", "emissions vs ref (%)"]].mean().unstack("label").droplevel("rho")
    return table.rename(columns={"bill vs ref (%)": "bill vs DBMP (%)", "emissions vs ref (%)": "emissions vs DBMP (%)"})


def plot_batch_baselines(results, figname="batch_baselines_rho"):
    """
        every static baseline, price side and carbon side, against DBMP (the reference of the price batch) : mean bill and
        emissions over the days for each rho, with W=1 at eta=1 and 0.5 for comparison. Two panels rather than a twin axis
    """
    df = versus_reference(results, reference=(0, 1))
    model_names = list(dict.fromkeys(df.sort_values("rho")["model_name"]))
    tex = {"YMP/YMCI": r"YMP / YMCI", "DBMCI": r"DBMCI", "W=1 eta=1": r"$W=1$, $\eta=1$", "W=1 eta=0.5": r"$W=1$, $\eta=0.5$"}
    fig, axes = new_figure(16, 6, 1, 2)
    width = 0.8 / len(BASELINE_SERIES)
    for ax, column, ylabel in zip(axes, ("bill vs ref (%)", "emissions vs ref (%)"), (r"Electricity bill vs DBMP (\%)", r"Emissions vs DBMP (\%)")):
        for j, (label, color) in enumerate(BASELINE_SERIES.items()):
            means = [df.loc[(df["model_name"] == model_name) & (df["label"] == label), column].mean() for model_name in model_names]
            ax.bar(np.arange(len(model_names)) + (j - (len(BASELINE_SERIES) - 1) / 2) * width, means, width=width * 0.92, color=color, label=tex[label])
        ax.axhline(0, color='k', linewidth=0.8)
        ax.set_xticks(range(len(model_names)))
        ax.set_xticklabels([rf"$\rho={latex_safe(rho_label(model_name))}$" for model_name in model_names])
        ax.set_ylabel(ylabel)
        ax.grid(axis='y', alpha=0.4)
    compact_legend(fig, axes[0].get_legend_handles_labels()[0])
    save_figure(fig, figname, "batch")
    return fig


def plot_batch_box(results, column, ylabel, figname, W=1, static_ticks=False):
    """
        distribution over the days of one column of relative_frame for W, one box per (eta, rho) : median line, mean diamond,
        whiskers at 1.5 IQR, outliers hidden. static_ticks : the name of the static at eta=1 and eta=0 under the tick (DBMP, DBMCI)
    """
    rel = relative_frame(results, W)
    model_names = list(dict.fromkeys(rel.sort_values("rho")["model_name"]))
    eta_list = sorted(rel["eta"].unique(), reverse=True)
    colors = rho_colors(model_names)
    fig, ax = new_figure(14, 6)
    width = 0.8 / len(model_names)
    for j, model_name in enumerate(model_names):
        data = [rel.loc[(rel["model_name"] == model_name) & (rel["eta"] == eta), column].dropna() for eta in eta_list]
        positions = np.arange(len(eta_list)) + (j - (len(model_names) - 1) / 2) * width
        boxes = ax.boxplot(data, positions=positions, widths=width * 0.85, patch_artist=True, showfliers=False, medianprops=dict(color='k'))
        for patch in boxes["boxes"]:
            patch.set_facecolor(colors[model_name])
        ax.plot(positions, [series.mean() for series in data], linestyle='none', marker='D', markersize=6, color='w', markeredgecolor='k')   # the mean, the box line being the median
    ax.axhline(0, color='k', linewidth=0.8)
    ax.set_xticks(range(len(eta_list)))
    ax.set_xticklabels(eta_ticklabels(eta_list, static=static_ticks))
    ax.set_ylabel(ylabel)
    ax.grid(axis='y', alpha=0.4)
    compact_legend(fig, [Patch(facecolor=colors[model_name], label=rf"$\rho={latex_safe(rho_label(model_name))}$") for model_name in model_names])
    save_figure(fig, figname, "batch")
    return fig


YEARLY = {"bill": ("YMP", r"Bill reduction vs YMP (\%)"), "emissions": ("YMCI", r"Emissions reduction vs YMCI (\%)")}   # quantity -> its yearly mean reference


def reduction_vs_yearly(results, W=1, quantity="emissions"):
    """
        bill (or emissions) reduction (%, > 0 = less) of DBMP, DBMCI and of W at every eta against YMP / YMCI of the same rho
        and day, i.e. against a placement accounted with the yearly mean price (or carbon intensity) of Europe.\n
        Returns: (means, stds), one row per rho, one column per run
    """
    df = versus_reference(results, reference=(-2, 1))
    df["reduction"] = -df[f"{quantity} vs ref (%)"]
    eta_list = sorted(df.loc[df["W"] == W, "eta"].unique(), reverse=True)
    columns = list(STATIC_MARKERS) + [run_label(W, eta) for eta in eta_list]
    df = df[df["label"].isin(columns)].sort_values("rho")
    grouped = df.groupby(["rho_label", "label"], sort=False)["reduction"]
    return grouped.mean().unstack("label")[columns], grouped.std().unstack("label")[columns]


def plot_batch_vs_yearly(results, W=1, figname="batch_reduction_vs_ymp_ymci"):
    """
        bill reduction against YMP and emissions reduction against YMCI as a function of eta, one colour per rho : W in solid
        lines, DBMP (hollow square) at the price-only end and DBMCI (hollow triangle) at the carbon-only end, in the colour of
        their rho. Means over the days, two panels rather than a twin axis
    """
    model_names = sorted({result["model_name"] for result in results}, key=rho_of)
    colors = rho_colors(model_names)
    fig, axes = new_figure(16, 7.5, 1, 2, sharex=True)
    for ax, quantity in zip(axes, YEARLY):
        means, _ = reduction_vs_yearly(results, W, quantity)
        dynamic = [column for column in means.columns if column not in STATIC_MARKERS]
        eta_list = [float(column.split("=")[-1]) for column in dynamic]
        for model_name in model_names:
            row = means.loc[rho_label(model_name)]
            ax.plot(eta_list, row[dynamic].values, marker='o', markersize=8, linewidth=2, color=colors[model_name], label=rf"$\rho={latex_safe(rho_label(model_name))}$")
            mark_static_ends(ax, {"DBMP": (1, row["DBMP"]), "DBMCI": (0, row["DBMCI"])}, colors[model_name], size=11)
        ax.set_xticks(eta_list)
        ax.set_xlabel(r"$\eta$ (weight of the price)")
        ax.set_ylabel(YEARLY[quantity][1])
        ax.grid(alpha=0.4)
    axes[0].invert_xaxis()     # from the price-only run to the carbon-only one, as on every other figure (shared x)
    compact_legend(fig, axes[0].get_legend_handles_labels()[0] + static_handles())
    save_figure(fig, figname, "batch")
    return fig


def plot_batch_vs_yearly_rho(results, W=1, figname="batch_reduction_vs_ymp_ymci_rho"):
    """ plot_batch_vs_yearly the other way round : rho on the x axis, one curve per eta of W (one single hue, darker = more carbon), DBMP and DBMCI dashed """
    fig, axes = new_figure(16, 7.5, 1, 2)
    for ax, quantity in zip(axes, YEARLY):
        means, _ = reduction_vs_yearly(results, W, quantity)
        dynamic = [column for column in means.columns if column not in STATIC_MARKERS]
        colors = eta_colors([float(column.split("=")[-1]) for column in dynamic])
        x = np.arange(len(means.index))
        for column in dynamic:
            eta = float(column.split("=")[-1])
            ax.plot(x, means[column].values, marker='o', markersize=8, linewidth=2, color=colors[eta], label=rf"{W_short_label(W)}, $\eta={eta:g}$")
        for label, marker in STATIC_MARKERS.items():
            ax.plot(x, means[label].values, marker=marker, markersize=9, linewidth=1.8, linestyle='--', color=BASELINE_COLORS[label], label=label)
        ax.set_xticks(x)
        ax.set_xticklabels([rf"$\rho={latex_safe(label)}$" for label in means.index])
        ax.set_ylabel(YEARLY[quantity][1])
        ax.grid(alpha=0.4)
    compact_legend(fig, axes[0].get_legend_handles_labels()[0])
    save_figure(fig, figname, "batch")
    return fig


def plot_batch_gain(results, W=1, figname="batch_gain_rho"):
    """
        distribution over the days of the gain of W on the blended cost over the daily best mean static of the same eta. The
        static reference changes with eta on purpose : it is the best fixed placement for the very objective W minimizes,
        DBMP at eta=1 (the reference of the price batch) and DBMCI at eta=0
    """
    return plot_batch_box(results, GAIN, rf"Gain of {W_short_label(W)} over DBM (\%)", figname, W, static_ticks=True)


def plot_batch_vs_date(results, eta=0.5, W=1, figname=None):
    """
        the bill and the emissions of W at one eta relative to its price-only run of the same day, day by day over 2025, one
        curve per rho : where the year sits behind the means. Two panels sharing the date axis rather than a twin axis
    """
    rel = relative_frame(results, W)
    rel = rel[rel["eta"] == eta]
    dates = sorted(rel["date"].unique())
    model_names = list(dict.fromkeys(rel.sort_values("rho")["model_name"]))
    colors = rho_colors(model_names)
    fig, axes = new_figure(16, 9, 2, 1, sharex=True)
    for ax, column, ylabel in zip(axes, ("bill vs eta=1 (%)", "emissions vs eta=1 (%)"), (r"Bill vs $\eta=1$ (\%)", r"Emissions vs $\eta=1$ (\%)")):
        for model_name in model_names:
            series = rel[rel["model_name"] == model_name].set_index("date")[column].reindex(dates)
            ax.plot(range(len(dates)), series.values, marker='o', markersize=4, linewidth=1.6, color=colors[model_name], label=rf"$\rho={latex_safe(rho_label(model_name))}$")
        ax.axhline(0, color='k', linewidth=0.8)
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.4)
    axes[-1].set_xticks(range(len(dates))[::2])     # one date label out of two, as DATE_TICK_STEP in simulations_bat_rho
    axes[-1].set_xticklabels([pd.Timestamp(date).strftime("%d/%m") for date in dates][::2], rotation=45, ha='right')
    compact_legend(fig, axes[0].get_legend_handles_labels()[0])
    save_figure(fig, figname or f"batch_vs_date_eta{eta:g}".replace(".", ""), "batch")
    return fig


def batch_zone_shares(results, model_name, W=1):
    """ share (%) of the VNF-slots hosted in each zone over the 41 days, for every eta of W : rows are zones, columns are eta's (decreasing) """
    shares = {}
    for eta in sorted({result["eta"] for result in results}, reverse=True):
        slots = Counter()
        for result in results:
            if result["model_name"] == model_name and result["W"] == W and result["eta"] == eta:
                slots.update(result["zone_slots"])
        if slots:
            total = sum(slots.values())
            shares[eta] = {zone: 100 * count / total for zone, count in slots.items()}
    return pd.DataFrame(shares).fillna(0)


def plot_batch_zone_occupancy(results, W=1, figname="batch_zone_occupancy_rho"):
    """ simulation.plot_rho_zone_occupancy over the whole batch : where the VNFs of W spend their time across the 41 days, for every eta and rho """
    model_names = sorted({result["model_name"] for result in results}, key=rho_of)
    colors = zone_colors()
    fig, axes = new_figure(18, 6.5, 1, len(model_names), sharey=True)
    handles = {}
    for ax, model_name in zip(np.atleast_1d(axes), model_names):
        shares = batch_zone_shares(results, model_name, W)
        stack_zone_shares(ax, shares, colors)
        ax.set_xticklabels([f"{eta:g}" for eta in shares.columns])
        ax.set_xlabel(r"$\eta$")
        ax.set_title(rf"$\rho={latex_safe(rho_label(model_name))}$")
        handles.update(zip(ax.get_legend_handles_labels()[1], ax.get_legend_handles_labels()[0]))
    np.atleast_1d(axes)[0].set_ylabel(r"Share of the VNF-slots (\%)")
    compact_legend(fig, [handles[latex_safe(zone)] for zone in colors if latex_safe(zone) in handles])
    save_figure(fig, figname, "batch")
    return fig


def duration_table(results):
    """ mean computation time of one run (s), per rho and kind of run, the runs of RUNS only """
    labels = [run_label(W, eta) for W, eta in RUNS]
    df = pd.DataFrame([{"rho": result["rho"], "rho_label": result["rho_label"], "run": run_label(result["W"], result["eta"]), "s": result["optim_duration"] * result["N"]} for result in results])
    df = df[df["run"].isin(labels)]
    table = df.pivot_table(index=["rho", "rho_label"], columns="run", values="s", aggfunc="mean").droplevel("rho")[labels]
    table["one scenario (min)"] = table[labels].sum(axis=1) / 60
    table["41 days (h)"] = df.groupby("rho_label")["s"].sum() / 3600
    return table


def mean_std(table):
    """ a table of agg(["mean", "std"]) columns turned into readable "mean ± std" strings, one column per metric """
    return pd.DataFrame({metric: [f"{mean:.2f} ± {std:.2f}" for mean, std in zip(table[(metric, "mean")], table[(metric, "std")])]
                         for metric in dict.fromkeys(table.columns.get_level_values(0))}, index=table.index)


if __name__ == "__main__":
    prices_df = read_csv(ROOT / "data" / PRICES_CSV)
    ensure_carbon_csv(prices_df)
    cases = build_case_list(prices_df)
    results = run_batch(cases)

    print(summary_table(results).round(2).to_string())
    print(baselines_table(results).round(2).to_string())
    plot_batch_tradeoff(results)
    plot_batch_gain(results)
    plot_batch_baselines(results)
    plt.show()
