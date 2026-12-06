import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.data_loader import load_data
from src.models.item_knn import ItemKNNModel
from src.models.popularity import PopularityModel

R = load_data("data")["interaction_matrix"]
PopularityModel().fit(R).save("saved_models/popularity.pkl")
m = ItemKNNModel(k=2000, shrink=100.0, pop_weight=0.01).fit(R)
m.save("saved_models/itemknn")
print(m, m.fit_seconds)