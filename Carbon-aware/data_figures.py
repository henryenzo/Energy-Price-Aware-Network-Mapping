"""
    Figures of the carbon data of an individual day (carbon_data.ipynb), for any of the days of DAYS : the consumption
    carbon intensity zone by zone, the price and the carbon intensity on the same time axis, production / consumption /
    imports, the electricity mix, the renewable and low-carbon shares, price against carbon intensity, the heatmap of the
    carbon intensity and the zone each eta pushes the VNFs to.

    The functions only build the figures, the notebook saves them as SVG in figures/data/ and export_pdfs writes the
    useful ones of every day as PDF in "Figures carbon-aware/data/<day>/", for the collaborators.

    Created on December 25th, 2026 by Enzo Henry
"""

from types import SimpleNamespace

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd

from simulation import HERE, ROOT, HOMOGENEITY, new_figure, compact_legend, zone_colors, carbon_zones, latex_safe, read_csv, node_signals
from optimiser import CARBON_ZONE_OVERRIDE, json_parser

TIMEZONE = "Europe/Brussels"
MODEL_NAME = "nobel-eu-8SFC"
ETA_LIST = [1, 0.75, 0.5, 0.25, 0]
PDF_DIR = HERE / "Figures carbon-aware" / "data"

# the 48 h of data around each individual simulation, and the simulated window (shaded on the figures)
DAYS = {
    # first individual simulation : 12 h from 09:00 UTC, prices and carbon intensity at 15 min
    "2025-11-03": dict(data_dir="individual_data", prices_csv="energy_prices_2025-11-03.csv", carbon_csv="individual_data/carbon_intensity_consumption.csv",
                       offset=36, N=24, time_stride=2, start="2025-11-03 00:00", end="2025-11-04 23:45", sim_start="2025-11-03 09:00", sim_end="2025-11-03 21:00",
                       # label offsets (points) of the zones whose labels would collide on price_vs_carbon_intensity, and its iso-cost levels
                       label_offsets={"FR": (6, -20, "left"), "IT_CNOR": (-6, 8, "right"), "BE": (6, -20, "left"), "ES": (6, -20, "left")}, iso_levels=np.arange(20, 140, 20)),
    # the whole day, on the 48 h block of the rho batch : hourly prices and carbon intensity (before 2025-10-01), held over the quarters
    "2025-06-30": dict(data_dir="individual_data_2025-06-30", prices_csv="energy_prices_batch_rho_sparse.csv", carbon_csv="batch_data/carbon_intensity_consumption.csv",
                       offset=3840, N=48, time_stride=2, start="2025-06-30 00:00", end="2025-07-01 23:45", sim_start="2025-06-30 00:00", sim_end="2025-07-01 00:00",
                       label_offsets={"CH": (6, -20, "left"), "HU": (-6, -20, "right"), "IT_NORD": (-6, 8, "right")}, iso_levels=np.arange(20, 200, 20)),
}

SOURCES = {     # source group -> Electricity Maps columns
    "Hydro": ["hydro", "hydro discharge"],
    "Wind": ["wind"],
    "Solar": ["solar"],
    r"Biomass \& geothermal": ["biomass", "geothermal"],
    "Nuclear": ["nuclear"],
    "Gas": ["gas"],
    "Coal": ["coal"],
    "Other": ["oil", "unknown", "battery discharge"],
}
# categorical slots of the reference palette, in an order that passes the colorblind checks between neighbours. Coal in dark gray on purpose
SOURCE_COLORS = dict(zip(SOURCES, ["#2a78d6", "#1baf7a", "#eda100", "#008300", "#6250d6", "#eb6834", "#545454", "#e87ba4"]))
VIEW_COLORS = {"production": "#2a78d6", "consumption": "#eb6834", "imports": "#7f7f7f"}


def load_day(day):
    """
        Prices and carbon data of the 48 h of DAYS[day], on the time grid of the prices : hourly carbon values are held
        over the four quarters, as the prices (and as simulation_bat_rho.ensure_carbon_csv).\n
        Returns: a namespace with the configuration of the day, prices, ci (production, consumption, imports), renewable, carbon_free, zones and colors
    """
    d = SimpleNamespace(name=day, **DAYS[day])
    d.data = HERE / d.data_dir
    d.block = slice(pd.Timestamp(d.start, tz="UTC"), pd.Timestamp(d.end, tz="UTC"))
    d.sim_start, d.sim_end = pd.Timestamp(d.sim_start, tz="UTC"), pd.Timestamp(d.sim_end, tz="UTC")
    d.prices = read_csv(ROOT / "data" / d.prices_csv).loc[d.block]
    on_price_grid = lambda df: df.reindex(d.prices.index, method="ffill")
    d.ci = {view: on_price_grid(read_csv(d.data / f"carbon_intensity_{view}.csv")) for view in ("production", "consumption", "imports")}
    d.renewable = on_price_grid(read_csv(d.data / "renewable_percentage_consumption.csv"))
    d.carbon_free = on_price_grid(read_csv(d.data / "carbon_free_percentage_consumption.csv"))
    d.zones = carbon_zones()      # the 19 price zones in the order of map_topology.py, then GB
    d.colors = zone_colors(d.zones)
    assert d.ci["consumption"].index.equals(d.prices.index), "carbon and price data are not on the same time grid"
    # the consumption intensity of the figures must be the very one the simulation reads
    assert d.ci["consumption"][d.zones].equals(read_csv(HERE / d.carbon_csv).loc[d.block, d.zones]), f"not the carbon intensity of {d.carbon_csv}"
    return d


def shade_simulation(ax, d):
    ax.axvspan(d.sim_start, d.sim_end, color="0.88", zorder=0, linewidth=0)


def time_axis(ax, tz=TIMEZONE):
    ax.xaxis.set_major_locator(mdates.HourLocator(byhour=(0, 6, 12, 18), tz=tz))
    # on two lines : 8 labels over 48 h, rotated they would eat the height of the axis. Plain text, DateFormatter wraps its
    # labels in a single LaTeX math group that the line break would cut in two
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, pos: mdates.num2date(x, tz=tz).strftime("%d/%m\n%H:%M")))


def plot_ci_consumption(d, zoom=False):
    """ consumption carbon intensity of every zone over the 48 h. zoom : only the zones that go under 200 gCO2eq/kWh at some point, the others would just cross the frame """
    df = d.ci["consumption"].tz_convert(TIMEZONE)
    zones = [zone for zone in d.zones if (df[zone] <= 200).any()] if zoom else d.zones
    fig, ax = new_figure(14, 9)
    for zone in zones:
        ax.plot(df.index, df[zone], color=d.colors[zone], linewidth=1.6, label=latex_safe(zone))
    shade_simulation(ax, d)
    ax.set_xlim(df.index[0], df.index[-1])
    if zoom:
        ax.set_ylim(0, 200)
    time_axis(ax)
    ax.set_xlabel(r"Time (Brussels)")
    ax.set_ylabel(r"Carbon intensity (gCO$_2$eq/kWh)")
    compact_legend(fig, ax.get_legend_handles_labels()[0])
    ax.grid(alpha=0.4)
    return fig


def plot_price_and_ci(d):
    """ two panels sharing the time axis. GB only on the carbon one, its prices are not free """
    fig, axes = new_figure(14, 11, 2, 1, sharex=True)
    for ax, df, ylabel in zip(axes, (d.prices, d.ci["consumption"]), (r"Price (EUR/MWh)", r"CI (gCO$_2$eq/kWh)")):
        df = df.tz_convert(TIMEZONE)
        for zone in d.zones:
            if zone in df:
                ax.plot(df.index, df[zone], color=d.colors[zone], linewidth=1.4, label=latex_safe(zone))
        shade_simulation(ax, d)
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.4)
    axes[1].set_xlim(df.index[0], df.index[-1])
    time_axis(axes[1])
    axes[1].set_xlabel(r"Time (Brussels)")
    compact_legend(fig, axes[1].get_legend_handles_labels()[0])
    return fig


def ci_means(d):
    """ mean carbon intensity of production, consumption and imports over the 48 h, zones sorted by consumption intensity """
    return pd.DataFrame({view: d.ci[view].mean() for view in VIEW_COLORS}).sort_values("consumption")


def plot_production_consumption_imports(d):
    means = ci_means(d)
    fig, ax = new_figure(14, 7.5)
    width = 0.27
    for j, view in enumerate(VIEW_COLORS):
        ax.bar(np.arange(len(means)) + (j - 1) * width, means[view], width=width * 0.92, color=VIEW_COLORS[view], label=view.capitalize())
    ax.set_xticks(range(len(means)))
    ax.set_xticklabels([latex_safe(zone) for zone in means.index], rotation=45, ha="right")
    ax.set_ylabel(r"Mean CI (gCO$_2$eq/kWh)")
    ax.grid(axis="y", alpha=0.4)
    ax.legend(loc="upper left")
    return fig


def mix_shares(d, view):
    """ share (%) of every source group in the energy produced or consumed over the 48 h, one row per zone. Pumping (negative hydro discharge) is left out """
    shares = {}
    for zone in d.zones:
        mix = read_csv(d.data / "mix" / f"{zone}_{view}.csv").loc[d.block].clip(lower=0).fillna(0)
        energy = pd.Series({group: mix[[c for c in columns if c in mix]].sum().sum() for group, columns in SOURCES.items()})
        shares[zone] = 100 * energy / energy.sum()
    return pd.DataFrame(shares).T


def plot_electricity_mix(d):
    """ production and consumption mixes side by side, zones in the order of plot_production_consumption_imports """
    order = ci_means(d).index
    fig, axes = new_figure(16, 9, 1, 2, sharey=True)
    for ax, view in zip(axes, ("production", "consumption")):
        shares = mix_shares(d, view).loc[order]
        left = np.zeros(len(order))
        for group in SOURCES:
            ax.barh(range(len(order)), shares[group], left=left, color=SOURCE_COLORS[group], edgecolor="white", linewidth=1, height=0.8, label=group)
            left += shares[group].values
        ax.set_xlim(0, 100)
        ax.set_title(view.capitalize())
        ax.set_xlabel(r"Share of the energy (\%)")
    axes[0].set_yticks(range(len(order)))
    axes[0].set_yticklabels([latex_safe(zone) for zone in order])
    axes[0].invert_yaxis()
    compact_legend(fig, axes[0].get_legend_handles_labels()[0])
    return fig


def plot_renewable(d):
    shares = pd.DataFrame({"renewable": d.renewable.mean(), "carbon_free": d.carbon_free.mean()}).sort_values("carbon_free", ascending=False)
    fig, ax = new_figure(14, 7.5)
    width = 0.4
    ax.bar(np.arange(len(shares)) - width / 2, shares["renewable"], width=width * 0.92, color="#1baf7a", label="Renewable")
    ax.bar(np.arange(len(shares)) + width / 2, shares["carbon_free"], width=width * 0.92, color="#6250d6", label=r"Low-carbon (renewable + nuclear)")
    ax.set_xticks(range(len(shares)))
    ax.set_xticklabels([latex_safe(zone) for zone in shares.index], rotation=45, ha="right")
    ax.set_ylabel(r"Consumption share (\%)")
    ax.set_ylim(0, 100)
    ax.grid(axis="y", alpha=0.4)
    ax.legend(loc="upper right")
    return fig


def price_ci_window(d):
    """ consumption carbon intensity and price of the zones that have a price, over the simulated window """
    window = slice(d.sim_start, d.sim_end - pd.Timedelta(minutes=15))
    common = [zone for zone in d.zones if zone in d.prices]
    return d.ci["consumption"].loc[window, common], d.prices.loc[window, common]


def plot_price_vs_ci(d):
    """ mean (and std in time) of every zone over the simulated window, with the iso-cost lines of the blended signal at eta = 0.5 """
    x, y = price_ci_window(d)
    fig, ax = new_figure(11, 8)
    for level in d.iso_levels:     # 0.5 * price + 0.5 * h * CI = level
        ci_range = np.array([0, 900])
        ax.plot(ci_range, 2 * level - HOMOGENEITY * ci_range, color="0.75", linestyle=":", linewidth=1, zorder=0)
    for zone in x.columns:
        ax.errorbar(x[zone].mean(), y[zone].mean(), xerr=x[zone].std(), yerr=y[zone].std(), fmt="o", markersize=9, color=d.colors[zone], ecolor=d.colors[zone], elinewidth=1, alpha=0.9)
        dx, dy, ha = d.label_offsets.get(zone, (6, 5, "left"))
        ax.annotate(latex_safe(zone), (x[zone].mean(), y[zone].mean()), textcoords="offset points", xytext=(dx, dy), ha=ha, fontsize=12)
    ax.set_xlim(0, (x.mean() + x.std()).max() * 1.05)
    ax.set_ylim(min(0, (y.mean() - y.std()).min()), (y.mean() + y.std()).max() * 1.05)
    ax.set_xlabel(r"Carbon intensity (gCO$_2$eq/kWh)")
    ax.set_ylabel(r"Day-ahead price (EUR/MWh)")
    ax.grid(alpha=0.4)
    return fig


def plot_heatmap(d):
    """ every zone over the 48 h, sorted by mean consumption intensity (cleanest on top), the vertical lines frame the simulated window """
    df = d.ci["consumption"][ci_means(d).index].T
    fig, ax = new_figure(14, 8)
    # rasterized : as vectors, the PDF and SVG viewers draw a hairline seam between every two cells
    mesh = ax.pcolormesh(df.columns, range(len(df)), df.values, cmap="Reds", shading="nearest", rasterized=True)
    ax.invert_yaxis()
    for bound in (d.sim_start, d.sim_end):
        ax.axvline(bound, color="k", linewidth=1.2)
    ax.set_yticks(range(len(df)))
    ax.set_yticklabels([latex_safe(zone) for zone in df.index])
    time_axis(ax)
    ax.set_xlabel(r"Time (Brussels)")
    fig.colorbar(mesh, ax=ax, label=r"Carbon intensity (gCO$_2$eq/kWh)", pad=0.01)
    return fig


def cheapest_zone(d, eta_list=ETA_LIST, model_name=MODEL_NAME):
    """ zone of the node that minimizes the blended signal, for every slot of the simulation (rows) and every eta (columns). London and Glasgow have the price of IE_SEM but the carbon intensity of GB """
    price, carbon = node_signals(model_name, d.prices_csv, d.carbon_csv, N=d.N, time_stride=d.time_stride, offset=d.offset)
    node_zone = {node: CARBON_ZONE_OVERRIDE.get(node, zone) for node, zone in json_parser(model_name, ROOT / "load_models.json")["node_country"].items()}
    return pd.DataFrame({eta: (eta * price + (1 - eta) * HOMOGENEITY * carbon).idxmin(axis=1).map(node_zone) for eta in eta_list})


def plot_cheapest_zone(d, eta_list=ETA_LIST):
    best = cheapest_zone(d, eta_list).T
    fig, ax = new_figure(14 if best.shape[1] <= 24 else 18, 4.5)     # wider for the whole day, the zone names are written in the cells
    for row, eta in enumerate(eta_list):
        for col, zone in enumerate(best.loc[eta]):
            ax.add_patch(plt.Rectangle((col, row), 1, 1, facecolor=d.colors[zone], edgecolor="white", linewidth=2))
            ax.text(col + 0.5, row + 0.5, latex_safe(zone), ha="center", va="center", fontsize=9, rotation=90)
    ax.set_xlim(0, best.shape[1])
    ax.set_ylim(len(eta_list), 0)
    ax.set_yticks(np.arange(len(eta_list)) + 0.5)
    ax.set_yticklabels([rf"$\eta={eta:g}$" for eta in eta_list])
    ax.set_xticks(np.arange(0, best.shape[1], 4) + 0.5)
    ax.set_xticklabels([t.strftime("%H:%M") for t in best.columns[::4]])
    ax.set_xlabel(r"Time (UTC)")
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    return fig


# the figures of the sections 1, 2, 3, 6, 7 and 8 of carbon_data.ipynb, the ones worth showing : file name -> function
USEFUL_FIGURES = {
    "carbon_intensity_consumption": plot_ci_consumption,
    "carbon_intensity_consumption_zoom": lambda d: plot_ci_consumption(d, zoom=True),
    "price_and_carbon_intensity": plot_price_and_ci,
    "carbon_intensity_production_consumption_imports": plot_production_consumption_imports,
    "price_vs_carbon_intensity": plot_price_vs_ci,
    "carbon_intensity_heatmap": plot_heatmap,
    "cheapest_signal_zone_per_eta": plot_cheapest_zone,
}


def export_pdfs(day, out_dir=None):
    """ the USEFUL_FIGURES of one day as PDF in out_dir, PDF_DIR/<day> by default """
    out_dir = out_dir or PDF_DIR / day
    out_dir.mkdir(parents=True, exist_ok=True)
    d = load_day(day)
    for name, plot in USEFUL_FIGURES.items():
        fig = plot(d)
        fig.savefig(out_dir / f"{name}.pdf", format="pdf")
        plt.close(fig)
        print(f"{out_dir.relative_to(HERE)}/{name}.pdf")


if __name__ == "__main__":
    for day in DAYS:
        export_pdfs(day)
