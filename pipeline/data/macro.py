"""Macro time series from FRED."""
import time

import pandas as pd
import requests
from tqdm import tqdm


def download_macro(series_dict, start, api_key):
    frames = {}
    for series_id, name in tqdm(series_dict.items(), desc="Fetching macro"):
        resp = requests.get(
            "https://api.stlouisfed.org/fred/series/observations",
            params={
                "series_id": series_id,
                "api_key": api_key,
                "file_type": "json",
                "observation_start": start,
                "sort_order": "asc",
            }
        )
        obs = resp.json().get("observations", [])
        s = pd.Series(
            {o["date"]: float(o["value"]) for o in obs if o["value"] != "."},
            name=name
        )
        s.index = pd.to_datetime(s.index)
        frames[name] = s
        time.sleep(0.1)
    return pd.DataFrame(frames).sort_index()
