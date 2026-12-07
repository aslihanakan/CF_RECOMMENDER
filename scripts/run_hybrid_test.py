"""Evaluate the validation-selected configurations on the held-out test split."""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_hybrid_validation import (catalog_coverage, configurations, load_adapters,
                                           load_split, metrics, pool_scores)
from src.data_loader import get_activity_groups
from src.evaluation import TIE_BREAK_SEED
from src.recommend import FROZEN_HYBRID_WEIGHTS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    paths = {name: args.output_dir / f"hybrid_final_test_{name}.csv"
             for name in ("comparison", "cold_items", "activity", "catalog")}
    if any(path.exists() for path in paths.values()):
        parser.error("Output files already exist. Select a new --output-dir.")

    candidates_by_user, interactions, seen = load_split("test")
    users = np.array(list(candidates_by_user))
    candidates = np.stack(list(candidates_by_user.values()))
    noise = np.random.default_rng(TIE_BREAK_SEED).random(candidates.shape) * 1e-10
    activity = get_activity_groups(pd.Series(np.diff(seen.indptr)))
    activity_masks = {name: np.isin(users, list(group)) for name, group in activity.items()}
    if not np.all(np.sum(list(activity_masks.values()), axis=0) == 1):
        raise ValueError("Every test user must belong to one train activity group")

    with threadpool_limits(limits=1):
        pop, cb, cf = load_adapters(interactions, seen)
        known = cb.item_cf_known[candidates]
        profile = cb.model.has_profile_mask[users, None]
        seen_items = seen.getnnz(axis=0) > 0
        cold_masks = {
            "no_positive_train": ~known[:, 0],
            "never_seen_in_train": ~seen_items[candidates[:, 0]],
            "positive_train": known[:, 0],
        }
        print(f"Scoring {len(users)} test users with {candidates.shape[1]} candidates", flush=True)
        scores = pool_scores(pop, cb, cf, users, candidates)
        overall, cold, by_activity = [], [], []
        for name, alpha, values in configurations(scores, known, profile, FROZEN_HYBRID_WEIGHTS):
            model = dict(model=name, alpha=alpha)
            overall.append(dict(**model, **metrics(candidates, values, noise)))
            for group, subset in cold_masks.items():
                cold.append(dict(**model, target_group=group, **metrics(candidates, values, noise, subset)))
            for group, subset in activity_masks.items():
                by_activity.append(dict(**model, activity_group=group, **metrics(candidates, values, noise, subset)))
        del scores, values, noise
        catalog = catalog_coverage(users, pop, cb, cf, FROZEN_HYBRID_WEIGHTS)

    results = dict(comparison=pd.DataFrame(overall).merge(catalog, on="model", validate="one_to_one"),
                   cold_items=pd.DataFrame(cold), activity=pd.DataFrame(by_activity), catalog=catalog)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in results.items():
        frame.to_csv(paths[name], mode="x", index=False, float_format="%.10g")
        print(paths[name], flush=True)


if __name__ == "__main__":
    main()
