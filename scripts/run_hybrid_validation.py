"""Compare saved CF and CB models on validation and write new result files."""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data_loader import N_ITEMS, _build_candidates
from src.evaluation import K, TIE_BREAK_SEED
from src.recommend import (FROZEN_HYBRID_WEIGHTS, blend_scores, load_saved_adapters,
                           load_training_matrices, require_aligned_scores)

CF_MODELS = tuple(FROZEN_HYBRID_WEIGHTS)
ALPHAS = np.arange(11) / 10
CATALOG_USERS = 10_000
ONBOARDING_USERS = 5_000
FILES = {
    "sweep": "hybrid_common_val_alpha.csv",
    "overall": "hybrid_common_val_comparison.csv",
    "cold": "hybrid_common_val_cold_items.csv",
    "catalog": "hybrid_common_val_catalog.csv",
    "onboarding": "hybrid_common_val_onboarding.csv",
}


def load_split(split):
    data = ROOT / "data"
    holdout = pd.read_csv(data / f"{split}.csv", usecols=["user_idx", "item_idx", "label"])
    negatives = pd.read_csv(data / "eval_negatives.csv").set_index("user_idx")
    candidates = _build_candidates(holdout, dict(zip(negatives.index, negatives.to_numpy())), "label")
    interactions, seen = load_training_matrices(data)
    return candidates, interactions, seen


def load_validation():
    return load_split("val")


def load_adapters(interactions, seen):
    return load_saved_adapters(interactions, seen, ROOT / "saved_models")


def pool_scores(pop, cb, cf, users, candidates, preferences=None):
    """Materialize each component once and validate the adapter row order."""
    scores = {name: np.empty(candidates.shape) for name in ("Content-Based", *cf)}
    for start in range(0, len(users), 1000):
        chunk = slice(start, start + 1000)
        rows, user_ids = candidates[chunk], users[chunk]
        if preferences is None:
            def score(adapter):
                return adapter.score(user_ids, rows, mode="offline", target_items=rows[:, 0])
            expected_users = np.repeat(user_ids, rows.shape[1])
        else:
            def score(adapter):
                return pd.concat([adapter.score_from_items(liked, row)
                                  for liked, row in zip(preferences[chunk], rows)], ignore_index=True)
            expected_users = np.full(rows.size, -1)

        content = score(cb)
        if (not np.array_equal(content.item_idx.to_numpy(), rows.ravel())
                or not np.array_equal(content.user_idx.to_numpy(), expected_users)):
            raise ValueError("Adapter output does not match the evaluation candidates")
        scores["Content-Based"][chunk] = content.score.to_numpy().reshape(rows.shape)
        for name, adapter in cf.items():
            collaborative = score(adapter)
            require_aligned_scores(collaborative, content)
            scores[name][chunk] = collaborative.score.to_numpy().reshape(rows.shape)

    scores["Popularity"] = pop.score(0, np.arange(N_ITEMS))[candidates]
    return scores


def metrics(candidates, scores, noise, subset=slice(None)):
    """Existing Top-K metrics with the same tie-break and no global cold penalty."""
    candidates = candidates[subset]
    scores = scores[subset]
    order = np.argsort(-(scores + noise[subset]), axis=1)[:, :K]
    hit, position = np.where((order == 0) & np.isfinite(scores[:, :1]))
    ranked_items = np.take_along_axis(candidates, order, axis=1)
    supported = np.isfinite(np.take_along_axis(scores, order, axis=1))
    unique = np.unique(ranked_items[supported]).size
    n_users = len(candidates)
    hr = len(hit) / n_users
    return dict(n_users=n_users, hr_at_10=hr,
                ndcg_at_10=np.sum(1 / np.log2(position + 2)) / n_users,
                precision_at_10=hr / K, recall_at_10=hr,
                pool_coverage_at_10_pct=100 * unique / N_ITEMS, pool_unique_items=unique)


def configurations(scores, known, profile, selected):
    """Yield the four baselines and the two hybrid configurations."""
    content = scores["Content-Based"]
    yield "Popularity", None, scores["Popularity"]
    for name in CF_MODELS:
        # Match the common Popularity fallback if no training profile is available.
        yield name, None, np.where(known, np.where(profile, scores[name], content), -np.inf)
    yield "Content-Based", None, content
    for name in CF_MODELS:
        yield f"{name} + CB", selected[name], blend_scores(scores[name], content, known & profile, selected[name])


def choose_weights(scores, candidates, known, profile, noise):
    rows, selected = [], {}
    for name in CF_MODELS:
        model_rows = []
        for alpha in ALPHAS:
            mixed = blend_scores(scores[name], scores["Content-Based"], known & profile, alpha)
            model_rows.append(dict(model=f"{name} + CB", alpha=alpha, **metrics(candidates, mixed, noise)))
        best = max(model_rows, key=lambda row: (row["ndcg_at_10"], row["hr_at_10"], -row["alpha"]))
        selected[name] = best["alpha"]
        for row in model_rows:
            row["selected"] = row is best
        rows.extend(model_rows)
    return pd.DataFrame(rows), selected


def catalog_coverage(users, pop, cb, cf, selected):
    """Score the full unseen catalog for the same seeded user sample for all models."""
    rng = np.random.default_rng(TIE_BREAK_SEED)
    sample = rng.choice(np.sort(users), CATALOG_USERS, replace=False)
    catalog = np.arange(N_ITEMS)
    popularity = pop.score(0, catalog)
    unique = {name: set() for name in ("Popularity", *CF_MODELS, "Content-Based",
                                       *(f"{name} + CB" for name in CF_MODELS))}
    for index, user in enumerate(sample, 1):
        content = cb.score([user], catalog)
        items = content.item_idx.to_numpy()
        known = content.cf_known.to_numpy()
        profile = cb.model.has_profile(user)
        scores = {"Popularity": popularity[items], "Content-Based": content.score.to_numpy()}
        for name, adapter in cf.items():
            collaborative = adapter.score([user], catalog) if profile else content
            require_aligned_scores(collaborative, content)
            scores[name] = collaborative.score.to_numpy()
        noise = rng.random(items.size) * 1e-10
        for name, _, values in configurations(scores, known, profile, selected):
            count = min(K, items.size)
            top = np.argpartition(-(values + noise), count - 1)[:count]
            unique[name].update(items[top[np.isfinite(values[top])]])
        if index % 2000 == 0:
            print(f"Full catalog: {index}/{CATALOG_USERS} users", flush=True)

    return pd.DataFrame(dict(model=name, catalog_n_users=CATALOG_USERS, catalog_unique_items=len(items),
                             catalog_coverage_at_10_pct=100 * len(items) / N_ITEMS)
                        for name, items in unique.items())


def onboarding(validation, interactions, pop, cb, cf, selected):
    rng = np.random.default_rng(TIE_BREAK_SEED)
    eligible = sorted(uid for uid in validation if interactions.indptr[uid + 1] - interactions.indptr[uid] >= 5)
    users = rng.choice(eligible, ONBOARDING_USERS, replace=False)
    candidates = np.stack([validation[uid] for uid in users])
    choices = np.stack([rng.choice(interactions.indices[interactions.indptr[uid]:interactions.indptr[uid + 1]],
                                  5, replace=False) for uid in users])
    noise = np.random.default_rng(TIE_BREAK_SEED).random(candidates.shape) * 1e-10
    known = cb.item_cf_known[candidates]
    rows = []
    for count in (3, 4, 5):
        scores = pool_scores(pop, cb, cf, users, candidates, choices[:, :count])
        for name, alpha, values in configurations(scores, known, True, selected):
            rows.append(dict(n_games=count, model=name, alpha=alpha, **metrics(candidates, values, noise)))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    paths = {name: args.output_dir / filename for name, filename in FILES.items()}
    if any(path.exists() for path in paths.values()):
        parser.error("Output files already exist. Select a new --output-dir.")

    validation, interactions, seen = load_validation()
    users = np.array(list(validation))
    candidates = np.stack(list(validation.values()))
    noise = np.random.default_rng(TIE_BREAK_SEED).random(candidates.shape) * 1e-10
    targets = candidates[:, 0]
    with threadpool_limits(limits=1):
        pop, cb, cf = load_adapters(interactions, seen)
        known = cb.item_cf_known[candidates]
        profile = cb.model.has_profile_mask[users, None]
        seen_items = np.asarray(seen.getnnz(axis=0)).ravel() > 0
        groups = {
            "no_positive_train": ~known[:, 0],
            "never_seen_in_train": ~seen_items[targets],
            "positive_train": known[:, 0],
        }
        print(f"Scoring {len(users)} validation users with {candidates.shape[1]} candidates", flush=True)
        scores = pool_scores(pop, cb, cf, users, candidates)
        sweep, selected = choose_weights(scores, candidates, known, profile, noise)
        print(f"Selected by validation NDCG@10: {selected}", flush=True)
        overall, cold = [], []
        for name, alpha, values in configurations(scores, known, profile, selected):
            overall.append(dict(model=name, alpha=alpha, **metrics(candidates, values, noise)))
            for group, subset in groups.items():
                cold.append(dict(model=name, alpha=alpha, target_group=group,
                                 **metrics(candidates, values, noise, subset)))
        del scores, values, noise
        print(f"Running matched onboarding for {ONBOARDING_USERS} users", flush=True)
        preferences = onboarding(validation, interactions, pop, cb, cf, selected)
        catalog = catalog_coverage(users, pop, cb, cf, selected)

    results = dict(sweep=sweep, overall=pd.DataFrame(overall).merge(catalog, on="model", validate="one_to_one"),
                   cold=pd.DataFrame(cold), catalog=catalog, onboarding=preferences)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in results.items():
        frame.to_csv(paths[name], mode="x", index=False, float_format="%.10g")
        print(paths[name], flush=True)


if __name__ == "__main__":
    main()
