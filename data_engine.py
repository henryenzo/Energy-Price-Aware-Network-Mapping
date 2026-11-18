"""
    Every input the optimization models need, in one module : the day-ahead energy prices fetched from the
    ENTSO-E transparency platform API or read back from a CSV, the parser of the test model JSON files, and
    the generators that produce the remaining parameters (random graphs, random prices, country assignment).

    It started as my first attempt at a generator of random parameters, hence the "random" / "stochastic"
    request keywords still accepted by the generators, but most of what it serves today is real data.

    TODO: random graph generator

    Created on June 23rd, 2026 by Enzo Henry
"""

import numpy as np
import matplotlib.pyplot as plt
import json
import requests
import urllib3
import pandas as pd
from entsoe import EntsoePandasClient
from entsoe.exceptions import NoMatchingDataError
import networkx as nx
from pathlib import Path



def generate_random_energy_price(num_time_slots, num_nodes, min_price=1, max_price=5):
    """
    Generates a random energy price for each node at each time slot.\n
    The prices are uniformly distributed between min_price and max_price.
    """
    return json.dumps({f"i{node+1}": np.random.randint(min_price, max_price + 1, size=num_time_slots).tolist() for node in range(num_nodes)})

#print(generate_random_energy_price(10, 10))    # that's for model3


def get_api_token():
    """
    Fetches the API token from the 'api_token' file.
    """
    with open('api_token', 'r') as file:
        return file.read().strip()
    
TOKEN = get_api_token()

COUNTRIES = {
    "France": "FR",
    "Germany_Luxemburg": "DE_LU",
    "Belgium": "BE",
    "Spain": "ES",
    "Northern_Italy": "IT_NORD",
    "Netherlands": "NL",
}

def fetch_energy_prices(start=None, end=None, country_list=COUNTRIES.values(), csv_file_name="energy_prices.csv"):
    """
    Fetch day-ahead prices for a list of ENTSO-E countries/zones and export to CSV.\n 
 
    Arguments:\n
    - start, end : pd.Timestamp (tz-aware, ex: pd.Timestamp("2024-01-01", tz="Europe/Brussels"))
    - country_list : list[str] - zone codes for ENTSO-E, for example I took: ["FR", "DE_LU", "BE", "ES", "IT_NORD", "NL"]
    - csv_file_name : str - name of the output CSV file
 
    Returns:\n
    df: pd.DataFrame indexed by datetime, one column per country/bidding zone (for example Germany and Luxemburg are merged, Italy is separate)
    """
    # those three lines solve some SSL issues on MacOS, I haven't tried on Windows/Ubuntu
    urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
    session = requests.Session()
    session.verify = False 
 
    client = EntsoePandasClient(api_key=TOKEN, session=session)
    data = {}

    if start is None or end is None:
        end = pd.Timestamp.now(tz="Europe/Brussels").floor("D")
        start = end - pd.Timedelta(days=1)

    for code in country_list:
        if code == "GB":
            # Because of Brexit, we don't have access to the UK day-ahead prices for free anymore, so let's just consider a great Ireland :-)
            print(f"London and Glasgow are set to the same price as Dublin")
            code = "IE_SEM"
        try:
            data[code] = client.query_day_ahead_prices(code, start=start, end=end)
        except NoMatchingDataError:
            print(f"No data available for {code}")
        except Exception as e:
            print(e)
 
    df = pd.DataFrame(data).sort_index()
    df.index.name = "datetime"

    # Apparently Swiss (CH) and Great Ireland (IE_SEM) only have a resolution of 1 hour so let's just ffill
    df.ffill(inplace=True)

    df.to_csv(f"data/{csv_file_name}", sep=",", decimal=".", encoding="utf-8-sig")
    return df

def chunk_already_in(df, start, end, country_list=None, min_rows_per_day=24):
    """
        Tells whether the [start, end) window is already covered by df, so fetch_energy_prices_for_days
        can be resumed without querying ENTSO-E again for the chunks it already downloaded.\n
        The test is deliberately loose (at least min_rows_per_day rows per day, and every requested zone
        present as a column) because the native resolution changes from one zone/period to the other.
    """
    if df is None or len(df) == 0:
        return False
    if country_list is not None and not set(country_list).issubset(set(df.columns)):
        return False
    n_days = max((end - start) / pd.Timedelta(days=1), 1)
    rows = df.loc[(df.index >= start) & (df.index < end)]
    return len(rows) >= min_rows_per_day * n_days


def fetch_energy_prices_for_days(days, country_list=COUNTRIES.values(), csv_file_name="energy_prices_sparse.csv", days_per_chunk=2, tz="UTC", resume=True, tmp_csv_file_name="_chunk_tmp.csv"):
    """
        Additive variant of fetch_energy_prices : instead of one continuous span, it fetches only the days
        we are interested in -- each of them together with the days_per_chunk-1 days that follow, so that a
        lifecycle starting on a selected day can last up to 24h -- and concatenates every chunk into a single CSV.\n
        A whole year at a 15 min resolution is 35k rows, this keeps only the few hundred rows the batch reads.

        Arguments:\n
        - days : list of dates ("YYYY-MM-DD" strings, datetime.date or pd.Timestamp), the days a scenario may start on
        - country_list : list[str] - zone codes for ENTSO-E
        - csv_file_name : str - name of the output CSV file, written in data/ as usual
        - days_per_chunk : int - consecutive days fetched per selected day (2 = the day and its "lendemain")
        - tz : str - timezone the days are interpreted in (UTC everywhere in the batch)
        - resume : bool - reuse the chunks already present in the CSV instead of fetching them again
        - tmp_csv_file_name : str - scratch file fetch_energy_prices writes each chunk to, deleted at the end

        Returns:\n
        df : pd.DataFrame indexed by datetime, one column per zone, sorted and without duplicates. Beware :
             the index is NOT continuous, there is a hole between two consecutive chunks -- which is the whole
             point of this function, so every reader working on row positions must check for it (see case_fits_sparse).
    """
    country_list = list(country_list)
    csv_path = Path("data") / csv_file_name

    existing = None
    if resume and csv_path.exists():
        existing = pd.read_csv(csv_path, sep=",", decimal=".", encoding="utf-8-sig", index_col="datetime", parse_dates=True)
        print(f"{len(existing)} rows already in '{csv_path}', only the missing chunks will be fetched")

    frames = [] if existing is None else [existing]
    for index, day in enumerate(days):
        start = pd.Timestamp(day)
        start = start.tz_localize(tz) if start.tzinfo is None else start.tz_convert(tz)
        start = start.floor("D")
        end = start + pd.Timedelta(days=days_per_chunk)
        if chunk_already_in(existing, start, end, country_list):
            print(f"[{index+1}/{len(days)}] {start.date()} -> {end.date()} already in the CSV, skipped")
            continue
        print(f"[{index+1}/{len(days)}] fetching {start.date()} -> {end.date()}")
        try:
            frames.append(fetch_energy_prices(start=start, end=end, country_list=country_list, csv_file_name=tmp_csv_file_name))
        except Exception as e:   # one failing day must not throw away everything already downloaded
            print(f"      /!\\ chunk dropped, the ENTSO-E query raised : {e}")

    df = pd.concat(frames).sort_index()
    df = df[~df.index.duplicated(keep="last")]
    df.index.name = "datetime"
    df.ffill(inplace=True)
    df.to_csv(csv_path, sep=",", decimal=".", encoding="utf-8-sig")

    tmp_path = Path("data") / tmp_csv_file_name
    if tmp_path.exists():
        tmp_path.unlink()

    print(f"{len(df)} rows written in '{csv_path}', covering {len(set(df.index.date))} days")
    return df


def resample_days_to_grid(df, days, resolution="15min", days_per_chunk=2, tz="UTC", verbose=True):
    """
        Puts every selected day chunk back on the SAME regular time grid, which the raw ENTSO-E download is not :
        the day-ahead market time unit switched from 60 min to 15 min on 2025-10-01, so a year of prices comes back
        with 24 rows a day until September and 96 a day from October on. Mixing both in one CSV breaks everything
        downstream, since the models count rows (time_stride, offset) instead of reading timestamps : a stride of 2
        would mean 30 min in October and 2 h in June, and a window would never look contiguous.\n
        Each chunk is reindexed on its own grid and forward-filled, which is exactly the treatment fetch_energy_prices
        already applies to the zones published hourly (CH, IE_SEM) : an hourly price is simply held over the four
        quarters it covers. Chunks are handled one by one so nothing is ever filled across a hole of the sparse CSV.\n
        It also drops the stray single row each chunk carries at its right end (the ENTSO-E range is inclusive).

        Arguments:\n
        - df : pd.DataFrame - the raw sparse download, as returned by fetch_energy_prices_for_days
        - days : list of dates - the selected days, same list that was given to the fetcher
        - resolution : str - target time step, "15min" to keep the finest granularity available
        - days_per_chunk : int - consecutive days per selected day, same value as the fetcher's

        Returns:\n
        df : pd.DataFrame on a regular grid inside each chunk (still sparse from one chunk to the next), one column per zone.
             A chunk the download did not fully cover is dropped rather than filled with anything.
    """
    chunks = []
    for day in days:
        start = pd.Timestamp(day)
        start = start.tz_localize(tz) if start.tzinfo is None else start.tz_convert(tz)
        start = start.floor("D")
        end = start + pd.Timedelta(days=days_per_chunk)
        grid = pd.date_range(start, end, freq=resolution, inclusive="left")

        chunk = df.loc[(df.index >= start) & (df.index < end)]
        if len(chunk) == 0 or chunk.index[0] > grid[0]:
            if verbose:
                print(f"chunk {start.date()} -> {end.date()} dropped, it doesn't start at 00:00 in the download")
            continue
        chunk = chunk.reindex(grid, method="ffill")   # an hourly price is held over the four quarters it covers
        if chunk.isna().any().any():
            if verbose:
                print(f"chunk {start.date()} -> {end.date()} dropped, some zones have no price over it")
            continue
        chunks.append(chunk)

    out = pd.concat(chunks).sort_index()
    out = out[~out.index.duplicated(keep="last")]
    out.index.name = "datetime"
    if verbose:
        print(f"{len(chunks)}/{len(days)} chunks kept, {len(out)} rows on a regular {resolution} grid")
    return out


def get_energy_prices_from_csv(csv_file_name="energy_prices.csv", time_slots=10, stride=1, country_list=None, starting_index=0):
    """
    Fetches energy prices from a CSV file and returns a dictionary of prices for each country/zone.\n
 
    Arguments:\n
    - csv_file_name : str - name of the input CSV file
    - time_slots : int - number of time slots to return 
    - stride : int - step size for selecting time slots
    - country_list : list[str] - list of country/zone codes to include (default: all available in the CSV)
 
    Returns:\n
    prices_dict - keys are country/zone codes, values are lists of prices for the specified time slots.
    """
    try:
        df = pd.read_csv(f"data/{csv_file_name}", sep=",", decimal=".", encoding="utf-8-sig", index_col="datetime", parse_dates=True)
    except FileNotFoundError:
        raise FileNotFoundError(f"CSV file not found, please run fetch_energy_prices(start, end, country_list) first")
    
    if country_list is None:
        country_list = df.columns.tolist()
    
    prices_dict = {}
    for code in country_list:
        assert code in df.columns, f"Column {code} not found"
        assert starting_index + time_slots*stride <= len(df), f"Requested {time_slots} time slots with stride {stride} from index {starting_index}, but the CSV only has {len(df)} rows"
        prices_dict[code] = df[code].iloc[starting_index:starting_index + time_slots*stride:stride].tolist()
    
    return prices_dict
    
def json_parser(model_name: str, file_name = "test_models.json") -> dict: # same as in optim_single_step.py
    """
        Helper function to parse the json file containing the test models and return the parameters of the model as a dict.\n
        Arguments:  
        - model_name: str, the name of the model to parse \n
        - file_name:  str, the name of the json file containing the test models (default: "test_models.json" is the one I used for tests) \n

        Returns: dict containing every paramters for the model (physGraph, sfc, availability, requirements etc)
    """

    with open(file_name, 'r') as file:
        test_models = json.load(file)["test_models"]
    #print(test_models["test_models"])
    for model in test_models:
        if model["model_name"] == model_name:
            return model["model_parameters"]
    raise ValueError(f"Model '{model_name}' does not exist")


def generate_virtual_graph(sfc_len=[7], mem_req=2, cpu_req=2, bw_req=2, req=None):
    """
        Generates a virtual graph and the associated parameters, that are considered all the same first
        Arguments:
        - sfc_len: list[int] - list of lengths of each SFC,
        - mem_req: int - memory requirement for each VNF,
        - cpu_req: int - CPU requirement for each VNF,
        - bw_req: int - bandwidth requirement for each VNF,
        - req: int or str - if an int is provided, it will set all requirements to that value, \n
                            if "random" is provided it will set all requirements to a random value between 1 and 5, \n
        
        Returns: \n
        str - a json string containing the virtual graph and the associated requirements to copy/paste directly in the json
    """
    sfcs_num = len(sfc_len)
    if sfcs_num == 1:
        virtualGraph = {}
        for vnf in range(sfc_len[0]):
            virtualGraph[f"v{vnf+1}"] = [f"v{vnf+2}"]
        virtualGraph[f"v{vnf+1}"] = []
        json_entry = '"virtualGraph": ' + json.dumps(virtualGraph) + ',\n'

        # this sets all requirements to the same value if req is used
        if isinstance(req, int):
            mem_req = req
            cpu_req = req
            bw_req = req 
        elif req == "random" or req == "stochastic" or req == "rand":
            mem_req = np.random.randint(1, 5)
            cpu_req = np.random.randint(1, 5)
            bw_req = np.random.randint(1, 5)
        
        computing_req = {}
        memory_req = {}
        bandwidth_req = {} 
        for vnf in virtualGraph.keys():
            computing_req[vnf] = cpu_req
            memory_req[vnf] = mem_req
            bandwidth_req[vnf] = {virtualGraph[vnf][i]: bw_req for i in range(len(virtualGraph[vnf]))}
        json_entry = json_entry + '"computing_requirements": ' + json.dumps(computing_req) + ',\n' + '"memory_requirements": ' + json.dumps(memory_req) + ',\n' + '"bandwidth_requirements_dict": ' + json.dumps(bandwidth_req) + ',\n'
        return json_entry
    else:
        virtualGraph = {}
        for sfc in range(sfcs_num):
            for vnf in range(sfc_len[sfc]):
                virtualGraph[f"s{sfc+1}v{vnf+1}"] = [f"s{sfc+1}v{vnf+2}"]
            virtualGraph[f"s{sfc+1}v{vnf+1}"] = []
        json_entry = '"virtualGraph": ' + json.dumps(virtualGraph) + ',\n'

        # this sets all requirements to the same value if req is used
        if req:
            mem_req = req
            cpu_req = req
            bw_req = req 
        
        computing_req = {}
        memory_req = {}
        bandwidth_req = {} 
        for vnf in virtualGraph.keys():
            computing_req[vnf] = cpu_req
            memory_req[vnf] = mem_req
            bandwidth_req[vnf] = {virtualGraph[vnf][i]: bw_req for i in range(len(virtualGraph[vnf]))}
        json_entry = json_entry + '"computing_requirements": ' + json.dumps(computing_req) + ',\n' + '"memory_requirements": ' + json.dumps(memory_req) + ',\n' + '"bandwidth_requirements_dict": ' + json.dumps(bandwidth_req) + ',\n'
        return json_entry

def generate_random_graph(num_nodes, edge_prob=None, viz=True):
    """
    Generates a random directed graph represented as an adjacency list.\n
    Arguments:\n
    - num_nodes: int - number of nodes in the graph\n
    - edge_prob: float - probability of an edge existing between any two nodes\n

    Returns:\n
    a string to copy/paste dirctly in the json file, representing the graph as an adjacency list
    """
    if edge_prob is None:
        edge_prob = 2/num_nodes**1.5  # default edge probability
    graph = {}
    for i in range(num_nodes):
        graph[f"i{i+1}"] = [f"i{j+1}" for j in range(num_nodes) if (j != i and np.random.rand() < edge_prob)] 

    for i in range(num_nodes):
        if not graph[f"i{i+1}"]:
            # ensure that each node has at least one outgoing edge
            j = np.random.choice([j for j in range(num_nodes) if j != i])
            graph[f"i{i+1}"].append(f"i{j+1}")
    for i in range(num_nodes):
        if not any(f"i{i+1}" in graph[f"i{j+1}"] for j in range(num_nodes) if j != i):
            # ensure that each node has at least one incoming edge
            j = np.random.choice([j for j in range(num_nodes) if j != i])
            graph[f"i{j+1}"].append(f"i{i+1}")
    for i in range(num_nodes):
        graph[f"i{i+1}"] = list(set(graph[f"i{i+1}"]))  # remove duplicates
    for i in range(num_nodes):
        for j in graph[f"i{i+1}"]:
            if f"i{i+1}" not in graph[j]:
                graph[j].append(f"i{i+1}")  # ensure bidirectionality
    graph_str = '"physGraph": ' + json.dumps(graph) + ',\n'

    if viz:
        quick_visualize(graph)
    return graph_str

def quick_visualize(graph_dict):
    """
    Quick visualization of a graph represented as an adjacency list with networkX (that I should have used to generate random graphs but whatever).\n
    """
    G = nx.DiGraph(graph_dict)
    pos = nx.spring_layout(G)
    nx.draw(G, pos, with_labels=True, node_color='lightblue', node_size=200, font_size=10, font_weight='bold', arrowsize=20)
    plt.title("Graph Visualization")
    plt.show()

def clusterize_graph(graph_dict, countries : list[str] = COUNTRIES.values()):
    """
    Clusterizes a graph represented as an adjacency list into subgraphs based on the provided countries.\n
    The clusterization is done using K-means clustering on the node positions obtained from a spring layout
    Arguments:\n
    - graph_dict: dict - adjacency list representation of the graph\n
    - countries: list[str] - list of country names that will be the clusters,\n

    Returns:\n
    a string to copy/paste dirctly in the json file, representing node_country as a dict with node names as keys and country names as values
    """
    from sklearn.cluster import KMeans   # imported here and not at the top : sklearn drags scipy in, and this is the only function that needs it
    G = nx.DiGraph(graph_dict)
    pos = nx.spring_layout(G)
    node_positions = np.array([pos[node] for node in G.nodes()])
    kmeans = KMeans(n_clusters=len(countries), random_state=0).fit(node_positions)
    labels = kmeans.labels_
    node_country = {node: countries[labels[i]] for i, node in enumerate(G.nodes())}
    return '"node_country": ' + json.dumps(node_country) + ',\n'


def mean_european_price(prices_csv = "energy_prices_2025_41d.csv", year = 2025):
    df = pd.read_csv(Path("data") / prices_csv, sep=",", decimal=".", encoding="utf-8-sig", index_col="datetime", parse_dates=True)
    df = df[df.index.year == year]

    total = 0
    for zone in df.columns:
        for price in df[zone]:
            total += price
    mean = total / (len(df) * len(df.columns))

    print(f"mean price over Europe in {year} : {mean:.2f} EUR/MWh")
    return mean



    

if __name__ == "__main__":
    # start = pd.Timestamp("2026-07-23", tz="Europe/Brussels")
    # end = pd.Timestamp("2026-07-26", tz="Europe/Brussels")
    # country_list = list(COUNTRIES.values())

    # model = json_parser("nobel-eu")
    # country_list = list(set(model["node_country"].values()))

    #fetch_energy_prices(country_list=country_list, csv_file_name="energy_prices.csv", start=start, end=end)

    #print(generate_virtual_graph([7]))
    #random_graph = generate_random_graph(50)
    #print(random_graph)
    mean_european_price()
