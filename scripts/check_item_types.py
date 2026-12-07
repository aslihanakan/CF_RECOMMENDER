"""scripts/check_item_types.py -- ürün türü sınıflandırmasını örneklerle gözden geçirmek için."""
import sys
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT))
from src.item_types import classify_items
it = pd.read_csv(ROOT / "data/items.csv"); it["type"] = classify_items(it)
print("Dağılım:", it.type.value_counts().to_dict())
pd.set_option("display.width", 200); pd.set_option("display.max_colwidth", 80)
for t in ("game", "accessory", "console", "other"):
    print(f"\n--- {t} (rastgele 12) ---"); print(it[it.type == t].sample(12, random_state=1).title_clean.to_string())
