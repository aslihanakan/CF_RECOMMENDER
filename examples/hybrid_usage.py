"""Use the frozen ALS + CB recommender with the saved model files."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.recommend import load_recommender


def main():
    model = load_recommender(ROOT / "data", ROOT / "saved_models")
    recommendations = {
        "existing_user": model.recommend_for_user(user_idx=5, k=5),
        "preference_form": model.recommend_from_items(item_idxs=[0, 10, 25], k=5),
    }
    print(json.dumps(recommendations, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
