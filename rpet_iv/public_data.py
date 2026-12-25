"""Public real-world datasets, downloaded on first use and checked against a known fingerprint."""
import hashlib
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

FOLDER = Path(__file__).resolve().parents[1] / "data"
REFINERY_URL = ("https://raw.githubusercontent.com/mimikousi/sample_data/"
                "4b6c95896f32f44f01bc1425d5a2595beb1e55eb/debutanizer/debutanizer_data.txt")
REFINERY_SHA256 = "03ce599a6bac1239558cb475f6e81a26e431981ac7ece3c1825c7bdaf53471d8"


def fetch(url, name, sha256):
    path = FOLDER / name
    if not path.exists():
        content = urllib.request.urlopen(url, timeout=60).read()
        if hashlib.sha256(content).hexdigest() != sha256:
            raise OSError(f"{name} does not match the expected version.")
        FOLDER.mkdir(exist_ok=True)
        path.write_bytes(content)
    return path


def refinery():
    """Debutanizer column, Fortuna et al. 2005. Every value is scaled 0 to 1."""
    a = np.loadtxt(fetch(REFINERY_URL, "debutanizer_data.txt", REFINERY_SHA256), skiprows=5)
    return pd.DataFrame(a, columns=["top_temp", "top_pressure", "reflux", "flow_next", "tray6_temp",
                                    "bottom_temp_a", "bottom_temp_b", "butane"])


SHIPPED = Path(__file__).resolve().parents[1] / "datasets"


def moulding():
    """1,000 real polypropylene moulding batches (CC BY 4.0, see datasets/README.md)."""
    names = {"Tinj": "injection_temperature", "tinj": "injection_time", "Pinj": "injection_pressure",
             "Ph": "holding_pressure", "Bp": "back_pressure", "th": "holding_time", "weight_avg": "part_weight"}
    return pd.read_csv(SHIPPED / "polypropylene_moulding.csv")[list(names)].rename(columns=names)


def pla_speed_trial():
    """One day's real PLA trial: chain length (molar mass) at several speeds and two temperatures."""
    d = pd.read_csv(SHIPPED / "pla_extrusion.csv")
    d = d[d["TestName"] == "MIR4"]
    return pd.DataFrame({"feed_rate": d["FeedRate"], "barrel": d["Zone4Temp"], "molar_mass": d["Mw(Da)"] / 1000})
