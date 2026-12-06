"""
scripts/train_content_based.py
Content-Based modelini eğitir ve saved_models/content_based/ klasörüne kaydeder.
Yalnızca train verisini kullanır (interaction_matrix = train, label == 1); val/test'e dokunmaz.

Çalıştırma (proje kökünden):
    python scripts/train_content_based.py
"""
import io
import contextlib
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import load_data
from src.models.content_based import ContentBasedModel, load_dup_groups, load_item_texts

OUT_DIR = PROJECT_ROOT / "saved_models" / "content_based"
DATA_DIR = PROJECT_ROOT / "data"


def main() -> None:
    with contextlib.redirect_stdout(io.StringIO()):
        data = load_data(str(DATA_DIR))
    t0 = time.time()
    model = ContentBasedModel(max_df=0.3).fit(
        data["interaction_matrix"], load_item_texts(str(DATA_DIR)), load_dup_groups(str(DATA_DIR))
    )
    model.save(str(OUT_DIR))
    size_mb = sum(p.stat().st_size for p in OUT_DIR.iterdir()) / 1e6
    print(f"Content-Based model kaydedildi: {OUT_DIR}")
    print(f"  {model}")
    print(f"  süre: {time.time() - t0:.1f} sn | klasör boyutu: {size_mb:.0f} MB")
    print("  Not: saved_models/ .gitignore'dadır; model repoya girmez, bu betikle yeniden üretilir.")


if __name__ == "__main__":
    main()
