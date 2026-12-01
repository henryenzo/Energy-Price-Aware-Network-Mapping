"""
    Carbon data of the electricity consumed by the nobel-eu nodes, fetched from the Electricity Maps API : electricity
    mix, carbon intensity of the production and of the consumption, carbon intensity of the imports, renewable and
    low-carbon (carbon-free) percentages.

    Every scalar quantity is exported as one CSV indexed by datetime (UTC), one column per zone named after the ENTSO-E
    codes of node_country, so it lines up with the price CSVs of ../data. Mixes and flows are one CSV per zone instead,
    one column per source or neighbour zone.

    The API key is read from a file named 'electricitymaps_api_key' at the root of the repository.

    Created on November 18th, 2026 by Enzo Henry
"""

import json
import time
from pathlib import Path

import pandas as pd
import requests


HERE = Path(__file__).resolve().parent
API_URL = "https://api.electricitymaps.com/v3"
MAX_RANGE = pd.Timedelta(days=4)    # longest past-range the API accepts for 15 minute data


def get_api_key():
    """
    Fetches the Electricity Maps API key from the 'electricitymaps_api_key' file.
    """
    with open(HERE.parent / "electricitymaps_api_key", "r") as file:
        return file.read().strip()


# ENTSO-E code of node_country (nobel-eu) -> Electricity Maps zone
ZONES = {
    "FR": "FR",
    "DE_LU": "DE",          # Luxembourg is a zone of its own on Electricity Maps, negligible next to Germany
    "BE": "BE",
    "ES": "ES",
    "IT_NORD": "IT-NO",
    "IT_CNOR": "IT-CNO",
    "NL": "NL",
    "NO_1": "NO-NO1",
    "SE_3": "SE-SE3",
    "DK_2": "DK-DK2",
    "IE_SEM": "IE",         # the SEM is Ireland + Northern Ireland, Dublin is the only nobel-eu node actually in it
    "GB": "GB",             # London and Glasgow are priced as IE_SEM (Brexit), but Electricity Maps does publish GB
    "PL": "PL",
    "CZ": "CZ",
    "AT": "AT",
    "HU": "HU",
    "HR": "HR",
    "RS": "RS",
    "GR": "GR",
    "CH": "CH",
}

# output file -> (endpoint, extra parameters, field holding the value)
# flowTraced=true is the consumption-based view (imports traced back to where they were produced, exports removed),
# flowTraced=false the production-based one. Emission factors are lifecycle ones by default, direct ones (combustion
# only) are only available for the consumption.
SCALAR_QUANTITIES = {
    "carbon_intensity_production": ("carbon-intensity", {"flowTraced": "false"}, "carbonIntensity"),
    "carbon_intensity_consumption": ("carbon-intensity", {"flowTraced": "true"}, "carbonIntensity"),
    "carbon_intensity_consumption_direct": ("carbon-intensity", {"flowTraced": "true", "emissionFactorType": "direct"}, "carbonIntensity"),
    "renewable_percentage_production": ("renewable-energy", {"flowTraced": "false"}, "value"),
    "renewable_percentage_consumption": ("renewable-energy", {"flowTraced": "true"}, "value"),
    "carbon_free_percentage_production": ("carbon-free-energy", {"flowTraced": "false"}, "value"),
    "carbon_free_percentage_consumption": ("carbon-free-energy", {"flowTraced": "true"}, "value"),
}


def query(session, endpoint, params, retries=5):
    """
    One GET on a past-range endpoint, retried with an exponential backoff on the rate limit and on server errors.\n
    Returns the JSON answer, or None if the API refused the request (unknown zone, no access).
    """
    for attempt in range(retries):
        response = session.get(f"{API_URL}/{endpoint}/past-range", params=params, timeout=60)
        if response.status_code == 200:
            return response.json()
        if response.status_code == 429 or response.status_code >= 500:
            time.sleep(2 ** attempt)
            continue
        print(f"{endpoint} {params['zone']} : HTTP {response.status_code} {response.text[:200]}")
        return None
    response.raise_for_status()


def fetch_range(session, endpoint, zone, start, end, params, granularity, raw_dir):
    """
    Fetches one endpoint for one zone over [start, end), split in chunks the API accepts.\n
    Every answer is cached as JSON in raw_dir, so a second run (or a run interrupted by the rate limit) only queries
    what is missing.\n

    Arguments:\n
    - session : requests.Session carrying the auth-token header
    - endpoint : str - for example "carbon-intensity", "electricity-mix"
    - zone : str - Electricity Maps zone key
    - start, end : pd.Timestamp (tz-aware), end excluded
    - params : dict - extra query parameters (flowTraced, emissionFactorType)
    - granularity : str - "15_minutes" like the day-ahead prices, or "hourly"
    - raw_dir : Path - cache folder

    Returns:\n
    records : list[dict] sorted by datetime, None if the API refused the zone
    """
    tag = "_".join(f"{key}-{value}" for key, value in sorted(params.items()))
    records = []
    chunk_start = start
    while chunk_start < end:
        chunk_end = min(chunk_start + MAX_RANGE, end)
        bounds = [t.tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ") for t in (chunk_start, chunk_end)]
        cache = raw_dir / ("_".join(filter(None, [endpoint, tag, zone, granularity, *bounds])).replace(":", "") + ".json")
        if cache.exists():
            answer = json.loads(cache.read_text())
        else:
            answer = query(session, endpoint, {"zone": zone, "start": bounds[0], "end": bounds[1], "temporalGranularity": granularity, **params})
            if answer is None:
                return None
            cache.write_text(json.dumps(answer))
        records += answer["data"]
        chunk_start = chunk_end
    return records


def scalar_series(records, field):
    """ records of a carbon-intensity / renewable-energy / carbon-free-energy answer, as a series indexed by datetime """
    if not records:
        return pd.Series(dtype=float)
    return pd.Series([r[field] for r in records], index=pd.to_datetime([r["datetime"] for r in records], utc=True), dtype=float)


def breakdown_frame(records, key):
    """ records of an electricity-mix (key "mix") or electricity-flows (key "import" / "export") answer, as a frame indexed by datetime, one column per source or neighbour zone """
    if not records:
        return pd.DataFrame()
    return pd.DataFrame([r[key] or {} for r in records], index=pd.to_datetime([r["datetime"] for r in records], utc=True), dtype=float)


def import_carbon_intensity(imports, neighbour_ci):
    """
    Carbon intensity of the imports of one zone : the consumption carbon intensity of every neighbour, weighted by the
    power imported from it. With the flow tracing of Electricity Maps a zone exports the mix it consumes, hence the
    consumption intensity of the neighbour and not its production one.\n

    Arguments:\n
    - imports : pd.DataFrame - power imported from each neighbour zone (MW), one column per neighbour
    - neighbour_ci : dict[str, pd.Series] - consumption carbon intensity of the neighbours Electricity Maps has data for

    Returns:\n
    ci : pd.Series (gCO2eq/kWh), NaN when the zone imports nothing. Neighbours without data are left out of the average.
    """
    known = [zone for zone in imports.columns if zone in neighbour_ci]
    weights = imports[known]
    ci = pd.DataFrame({zone: neighbour_ci[zone] for zone in known}).reindex(weights.index)
    valid = weights.notna() & ci.notna()
    total = weights.where(valid).sum(axis=1)

    missing = imports.drop(columns=known).sum().sum()
    if missing > 0.01 * imports.sum().sum():
        print(f"    {100 * missing / imports.sum().sum():.1f} % of the imported energy comes from zones without data ({', '.join(imports.columns.drop(known))})")

    return (weights * ci).where(valid).sum(axis=1) / total.where(total > 0)


def save_csv(df, path):
    """ same CSV format as the price files of ../data """
    df.index.name = "datetime"
    path.parent.mkdir(parents=True, exist_ok=True)
    df.sort_index().to_csv(path, sep=",", decimal=".", encoding="utf-8-sig")


def fetch_carbon_data(start, end, out_dir, zones=ZONES, granularity="15_minutes"):
    """
    Fetches every carbon quantity for every zone over [start, end) and exports them as CSV in out_dir :\n
    - <quantity>.csv for each entry of SCALAR_QUANTITIES, plus carbon_intensity_imports.csv, one column per zone
    - mix/<zone>_production.csv and mix/<zone>_consumption.csv, power per source (MW). "hydro discharge" and
    "battery discharge" are negative in the production mix when the storage is charging
    - flows/<zone>_imports.csv and flows/<zone>_exports.csv, power exchanged with each neighbour zone (MW)\n

    Arguments:\n
    - start, end : pd.Timestamp (tz-aware), end excluded
    - out_dir : Path - output folder, the raw API answers are cached in out_dir/raw
    - zones : dict[str, str] - output column name -> Electricity Maps zone key
    - granularity : str - "15_minutes" like the day-ahead prices, or "hourly"
    """
    session = requests.Session()
    session.headers["auth-token"] = get_api_key()
    raw_dir = out_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    def get(endpoint, zone, params):
        return fetch_range(session, endpoint, zone, start, end, params, granularity, raw_dir)

    for name, (endpoint, params, field) in SCALAR_QUANTITIES.items():
        df = pd.DataFrame({code: scalar_series(get(endpoint, zone, params), field) for code, zone in zones.items()})
        save_csv(df, out_dir / f"{name}.csv")
        print(f"{name}.csv written")

    ci_endpoint, ci_params, ci_field = SCALAR_QUANTITIES["carbon_intensity_consumption"]
    imports_ci = {}
    for code, zone in zones.items():
        print(f"{code} : mix and flows")
        for flow_traced, label in (("false", "production"), ("true", "consumption")):
            save_csv(breakdown_frame(get("electricity-mix", zone, {"flowTraced": flow_traced}), "mix"), out_dir / "mix" / f"{code}_{label}.csv")

        flows = get("electricity-flows", zone, {})
        imports = breakdown_frame(flows, "import").fillna(0)
        save_csv(imports, out_dir / "flows" / f"{code}_imports.csv")
        save_csv(breakdown_frame(flows, "export").fillna(0), out_dir / "flows" / f"{code}_exports.csv")

        # the neighbours that are nobel-eu zones themselves are already in the cache
        neighbour_ci = {}
        for neighbour in imports.columns:
            records = get(ci_endpoint, neighbour, ci_params)
            if records:
                neighbour_ci[neighbour] = scalar_series(records, ci_field)
        imports_ci[code] = import_carbon_intensity(imports, neighbour_ci)

    save_csv(pd.DataFrame(imports_ci), out_dir / "carbon_intensity_imports.csv")
    print("carbon_intensity_imports.csv written")

    print("share of estimated values in the consumption carbon intensity :")
    for code, zone in zones.items():
        records = get(ci_endpoint, zone, ci_params) or []
        methods = {r["estimationMethod"] for r in records if r["isEstimated"]}
        estimated = sum(r["isEstimated"] for r in records)
        print(f"    {code:8s} {100 * estimated / max(len(records), 1):5.1f} %" + (f" ({', '.join(map(str, methods))})" if methods else ""))


if __name__ == "__main__":
    # same window as ../data/energy_prices_2025-11-03.csv, the one of the individual simulation (simulations.py)
    start = pd.Timestamp("2025-11-03", tz="UTC")
    end = pd.Timestamp("2025-11-05", tz="UTC")
    fetch_carbon_data(start, end, HERE / "individual_data")
