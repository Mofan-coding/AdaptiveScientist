"""Reconstruct a discrete Buchwald–Hartwig substrate-transfer benchmark."""

import argparse
import hashlib
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd

from environments.lab import CandidatePool, ReplayTask


DATA_URL = "https://api.github.com/repos/doylelab/rxnpredict/git/blobs/b0228bbdd9819036cfbe5ca2643208b0bfad43c7"
DATA_BLOB_SHA1 = "b0228bbdd9819036cfbe5ca2643208b0bfad43c7"
CONDITIONS = ["ligand", "base", "additive"]
COLUMNS = ["aryl_halide", *CONDITIONS, "yield"]


def fetch_data(destination: Path) -> None:
    """Fetch a content-addressed upstream file and verify its Git blob digest."""
    import base64
    import json

    with urlopen(DATA_URL, timeout=60) as response:
        payload = json.load(response)
    data = base64.b64decode(payload["content"])
    header = f"blob {len(data)}\0".encode()
    if hashlib.sha1(header + data).hexdigest() != DATA_BLOB_SHA1:
        raise ValueError("Downloaded table does not match the pinned upstream Git blob.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(data)


def load_tasks(path: Path, minimum_candidates: int = 50) -> list[ReplayTask]:
    table = pd.read_csv(path, usecols=COLUMNS, keep_default_na=False)
    table["yield"] = pd.to_numeric(table["yield"], errors="coerce") / 100
    # Numeric availability defines the replay pool. Yield magnitude is kept
    # exclusively in the historical source fit or in the target outcome oracle.
    table = table.loc[np.isfinite(table["yield"]) & table["aryl_halide"].ne("")].copy()
    for column in CONDITIONS:
        table[column] = table[column].replace("", "(none)")
    # Average technical replicates within the same substrate and condition tuple.
    # That average is one oracle value and costs one query in this replay.
    outcomes = table.groupby(["aryl_halide", *CONDITIONS], as_index=False)["yield"].mean()
    counts = outcomes.groupby("aryl_halide", sort=True).size()
    tasks = [
        _substrate_task(outcomes, substrate)
        for substrate in counts[counts >= minimum_candidates].index
    ]
    if not tasks:
        raise ValueError("No substrate contains enough measured condition tuples.")
    return tasks


def _substrate_task(outcomes: pd.DataFrame, substrate: str) -> ReplayTask:
    source = outcomes.loc[outcomes["aryl_halide"].ne(substrate)]
    if source.empty:
        raise ValueError("Historical prior needs at least one distinct source substrate.")
    target = outcomes.loc[outcomes["aryl_halide"].eq(substrate)].sort_values(CONDITIONS)
    target_conditions = target[CONDITIONS]
    features = pd.get_dummies(target_conditions, columns=CONDITIONS, dtype=float)
    # Each categorical mismatch contributes exactly 1 to squared distance.
    x = features.to_numpy() / np.sqrt(2)
    source_mean = source["yield"].mean()
    historical = source.groupby(CONDITIONS)["yield"].agg(["sum", "count"])
    historical = historical.reindex(pd.MultiIndex.from_frame(target_conditions)).fillna(0)
    # Shrink each condition mean toward the overall source mean by two pseudo-observations.
    p = (historical["sum"] + 2 * source_mean) / (historical["count"] + 2)
    return ReplayTask(substrate, CandidatePool(x, p.to_numpy() - source_mean), target["yield"].to_numpy())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=fetch_data.__doc__)
    parser.add_argument("destination", type=Path)
    fetch_data(parser.parse_args().destination)
