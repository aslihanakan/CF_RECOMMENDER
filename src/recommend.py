"""Model-level CF + Content-Based scoring for existing and new users."""

from numbers import Integral
from pathlib import Path
from types import MappingProxyType

import numpy as np
import pandas as pd

from src.contract import ContractAdapter
from src.contract_cb import CBContractAdapter
from src.data_loader import N_ITEMS, N_USERS, build_seen_matrix
from src.filtering import validate_indices
from src.models.content_based import ContentBasedModel
from src.models.item_knn import ItemKNNModel
from src.models.mf import ALSModel
from src.models.popularity import PopularityModel


FROZEN_HYBRID_WEIGHTS = MappingProxyType({"Item-kNN": 0.6, "ALS": 0.8})


def load_training_matrices(data_dir):
    """Read train only and return the positive and all-seen matrices."""
    train = pd.read_csv(Path(data_dir) / "train.csv", usecols=["user_idx", "item_idx", "label"])
    interactions = build_seen_matrix(train[train.label == 1], N_USERS, N_ITEMS)
    return interactions, build_seen_matrix(train, N_USERS, N_ITEMS)


def load_saved_adapters(interactions, seen, models_dir, cf_models=FROZEN_HYBRID_WEIGHTS):
    """Load existing artifacts and check their compatibility with the train matrices."""
    models = Path(models_dir)
    n_users, n_items = interactions.shape
    pop = PopularityModel.load(str(models / "popularity.pkl"))
    cb = ContentBasedModel.load(str(models / "content_based"))
    if (cb.n_users, cb.n_items) != interactions.shape or not np.array_equal(
            cb.has_profile_mask, interactions.getnnz(axis=1) > 0):
        raise ValueError("Saved CB users or items do not match train.csv")
    train_popularity = np.asarray(interactions.sum(axis=0)).ravel()
    if pop.n_items != n_items or not np.array_equal(pop.item_scores, train_popularity):
        raise ValueError("Saved Popularity counts do not match train.csv")

    kwargs = dict(popularity_model=pop, interaction_matrix=interactions, seen_matrix=seen,
                  n_users=n_users, n_items=n_items)
    loaders = {"Item-kNN": (ItemKNNModel, "itemknn"), "ALS": (ALSModel, "mf")}
    adapters = {}
    for name in cf_models:
        model_type, folder = loaders[name]
        model = model_type.load(str(models / folder))
        saved_train = model.train_matrix
        if saved_train is None or saved_train.shape != interactions.shape or (saved_train != interactions).nnz:
            raise ValueError(f"Saved {name} interactions do not match train.csv")
        adapters[name] = ContractAdapter(model, **kwargs)
    return pop, CBContractAdapter(cb, **kwargs), adapters


def load_recommender(data_dir="data", models_dir="saved_models", cf_model="ALS"):
    """Load a frozen hybrid once and reuse it for recommendation requests."""
    if cf_model not in FROZEN_HYBRID_WEIGHTS:
        raise ValueError("cf_model must be 'ALS' or 'Item-kNN'")
    interactions, seen = load_training_matrices(data_dir)
    _, cb, cf = load_saved_adapters(interactions, seen, models_dir, (cf_model,))
    return HybridModel(cf[cf_model], cb, FROZEN_HYBRID_WEIGHTS[cf_model])


def blend_scores(cf_scores, cb_scores, use_cf, alpha):
    """Blend aligned, normalized scores and keep CB wherever CF is unavailable."""
    if not 0 <= alpha <= 1:
        raise ValueError("alpha must be between 0 and 1")

    cf_scores = np.asarray(cf_scores)
    cb_scores = np.asarray(cb_scores)
    use_cf = np.asarray(use_cf, dtype=bool)
    if cf_scores.shape != cb_scores.shape or use_cf.shape != cb_scores.shape:
        raise ValueError("CF scores, CB scores and the CF mask must have matching shapes")

    return np.where(use_cf, alpha * cf_scores + (1 - alpha) * cb_scores, cb_scores)


def require_aligned_scores(cf, cb):
    """Reject mismatched rows before combining adapter outputs positionally."""
    for column in ("user_idx", "item_idx", "cf_known"):
        if not np.array_equal(cf[column].to_numpy(), cb[column].to_numpy()):
            raise ValueError(f"CF and CB outputs differ in {column}")


class HybridModel:
    """Combine one CF adapter (Item-kNN or ALS) with a CB adapter.

    Both adapters use the same train matrices and ID mappings. Output shares
    their columns and candidate order. With no usable user profile, CB's
    Popularity fallback supplies the scores. Cold preference items can still
    form a CB profile even when none can supply CF evidence.
    """

    def __init__(self, cf_adapter, cb_adapter, alpha):
        if not 0 <= alpha <= 1:
            raise ValueError("alpha must be between 0 and 1")
        self.cf_adapter = cf_adapter
        self.cb_adapter = cb_adapter
        self.alpha = float(alpha)

    def _combine(self, cf, cb, use_cf):
        require_aligned_scores(cf, cb)
        result = cb.copy()
        result["score"] = blend_scores(cf["score"], cb["score"], use_cf, self.alpha)
        return result

    def score(self, users, candidates, mode="live", target_items=None):
        cb = self.cb_adapter.score(users, candidates, mode=mode, target_items=target_items)
        profiles_by_user = {uid: self.cb_adapter.model.has_profile(uid) for uid in cb["user_idx"].unique()}
        profiles = cb["user_idx"].map(profiles_by_user).to_numpy(dtype=bool)
        use_cf = cb["cf_known"].to_numpy() & profiles
        if not use_cf.any():
            return cb

        cf = self.cf_adapter.score(users, candidates, mode=mode, target_items=target_items)
        return self._combine(cf, cb, use_cf)

    def score_from_items(self, item_idxs, candidates):
        cb = self.cb_adapter.score_from_items(item_idxs, candidates)
        liked, valid = validate_indices(item_idxs, self.cb_adapter.n_items, warn=False)
        if cb.empty or not self.cf_adapter.item_cf_known[liked[valid]].any():
            return cb

        cf = self.cf_adapter.score_from_items(item_idxs, candidates)
        return self._combine(cf, cb, cb["cf_known"].to_numpy())

    def _recommendation_candidates(self, candidates, k):
        if isinstance(k, bool) or not isinstance(k, Integral) or k < 1:
            raise ValueError("k must be a positive integer")
        n_items = self.cb_adapter.n_items
        if candidates is None:
            return np.arange(n_items)
        items, valid = validate_indices(candidates, n_items)
        return np.unique(items[valid])

    @staticmethod
    def _rank(scores, k):
        ranked = scores.sort_values(["score", "item_idx"], ascending=[False, True]).head(k)
        rows = ranked[["item_idx", "score", "cf_known"]].itertuples(index=False, name=None)
        return [dict(rank=rank, item_idx=int(item), score=float(score), cf_known=bool(known))
                for rank, (item, score, known) in enumerate(rows, 1)]

    def recommend_for_user(self, user_idx, k=10, candidates=None):
        """Rank unseen candidates for a user. The default candidate set is the full catalog."""
        if isinstance(user_idx, bool) or not isinstance(user_idx, Integral):
            raise TypeError("user_idx must be an integer")
        items = self._recommendation_candidates(candidates, k)
        return self._rank(self.score([user_idx], items), k)

    def recommend_from_items(self, item_idxs, k=10, candidates=None):
        """Rank candidates using preference-form selections and exclude the selected items."""
        items = self._recommendation_candidates(candidates, k)
        return self._rank(self.score_from_items(item_idxs, items), k)
