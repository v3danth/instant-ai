"""Segmentation evaluation on data with a known answer.

Rerun before and after any change to app/ml_models/cluster.py and quote both
numbers in the commit message.

    python -m evals.segmentation_eval            # includes the 20k-row cost run
    python -m evals.segmentation_eval --quick    # correctness only
"""

import argparse
import os
import subprocess
import sys
import tempfile
import warnings

import numpy as np
import pandas as pd

from app.ml_models import cluster
from app.utils.filename_utils import filename_cluster_defs_dict_pkl, filename_raw_data_csv
from app.utils.os_utils import list_sub_directories, load_from_pickle, save_to_pickle
from tests.sample_data import NUMERIC_DRIVERS, sales_frame

SEGMENT_FEATURES = NUMERIC_DRIVERS + ["Region", "Channel", "Customer Type"]


def blobs(true_k: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    centres = rng.uniform(-20, 20, (true_k, 2))
    points = np.vstack([rng.normal(c, 0.5, (60, 2)) for c in centres])
    return pd.DataFrame(points, columns=["f", "g"])


def k_recovered(seeds_per_k: int = 3) -> dict[int, int]:
    """For each true number of groups, how many datasets get that many segments."""
    hits = {}
    for true_k in (2, 3, 4, 5):
        hits[true_k] = sum(
            cluster.gaussian_clustering(blobs(true_k, seed), ["f", "g"])[1] == true_k
            for seed in range(seeds_per_k)
        )
    return hits


def segment_project(folder: str, rows: int) -> None:
    sales_frame(rows=rows).to_csv(os.path.join(folder, filename_raw_data_csv()), index=False)
    save_to_pickle(SEGMENT_FEATURES, os.path.join(folder, "features.pkl"))
    cluster.optimised_clustering(
        folder, os.path.join(folder, filename_raw_data_csv()), os.path.join(folder, "features.pkl")
    )


def definitions_match_rows(rows: int = 2000) -> tuple[int, int]:
    """Segments whose definition's means are the means of the segment's own rows."""
    with tempfile.TemporaryDirectory() as folder:
        segment_project(folder, rows)
        definitions = load_from_pickle(os.path.join(folder, filename_cluster_defs_dict_pkl()))
        segments = sorted(list_sub_directories(folder))
        matched = 0
        for name in segments:
            label = int(name.removeprefix("cluster_"))
            rows_of = pd.read_csv(os.path.join(folder, name, filename_raw_data_csv()))
            defined = definitions.get(label)
            if defined is None:
                continue
            means = defined.set_index("feature")["cluster_mean"].reindex(NUMERIC_DRIVERS)
            matched += np.allclose(means.values, rows_of[NUMERIC_DRIVERS].mean().values)
    return matched, len(segments)


def stale_segment_survives(rows: int = 600) -> bool:
    with tempfile.TemporaryDirectory() as folder:
        stale = os.path.join(folder, "cluster_9")
        os.makedirs(stale)
        sales_frame(rows=5).to_csv(os.path.join(stale, filename_raw_data_csv()), index=False)
        segment_project(folder, rows)
        return os.path.isdir(stale)


def cost_in_child(rows: int) -> tuple[float, float]:
    """Seconds and peak memory (GB) of one segmentation, in a fresh process so
    the peak is this run's alone."""
    code = (
        "import resource, sys, tempfile, time, warnings; warnings.simplefilter('ignore');"
        "from evals.segmentation_eval import segment_project;"
        "d = tempfile.mkdtemp(); t = time.perf_counter(); segment_project(d, int(sys.argv[1]));"
        "print(time.perf_counter() - t, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)"
    )
    out = subprocess.run(
        [sys.executable, "-c", code, str(rows)], capture_output=True, text=True, check=True
    ).stdout.split()
    peak_bytes = float(out[1]) * (1 if sys.platform == "darwin" else 1024)
    return float(out[0]), peak_bytes / 1e9


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quick", action="store_true", help="skip the 20k-row cost run")
    quick = parser.parse_args().quick
    warnings.simplefilter("ignore")

    hits = k_recovered()
    print("Number of segments recovered (3 datasets per true k):")
    for true_k, n in hits.items():
        print(f"  true k={true_k}  {n}/3")
    matched, total = definitions_match_rows()
    print(f"Definitions that describe their own segment's rows  {matched}/{total}")
    print(f"Stale segment from an earlier split survives        {stale_segment_survives()}")
    if not quick:
        for rows in (10000, 20000):
            seconds, peak = cost_in_child(rows)
            print(
                f"Segmenting {rows:>6d} rows                           {seconds:5.1f}s, peak {peak:.2f} GB"
            )


if __name__ == "__main__":
    main()
