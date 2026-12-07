"""
scripts/example_recommendations.py  (train + validation; TEST KULLANILMAZ)
Content-Based için örnek Top-10 öneriler: 3 kullanıcı (düşük/orta/yüksek aktivite) + tercih formu örneği.
Çıktı: results/example_recommendations_cb.md
"""
import sys, io, contextlib
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT))
from src.data_loader import load_data
from src.models.content_based import ContentBasedModel

with contextlib.redirect_stdout(io.StringIO()):
    data = load_data(str(ROOT / "data"))
cb = ContentBasedModel.load(str(ROOT / "saved_models/content_based"))
items = pd.read_csv(ROOT / "data/items.csv").set_index("item_idx")
R, seen, act, vc = data["interaction_matrix"], data["seen_matrix"], data["user_activity"], data["val_candidates"]
title = lambda i: str(items.at[int(i), "title_clean"])[:70]
plat = lambda i: str(items.at[int(i), "sub_category"])
npos = np.diff(R.indptr)
rng = np.random.default_rng(7)
groups = [("Düşük aktivite (3 etkileşim)", (act == 3)), ("Orta aktivite (4-6)", act.between(4, 6)), ("Yüksek aktivite (7+)", act >= 7)]
out = ["# Content-Based Örnek Öneriler (Top-10)\n",
       "Öneriler tekilleştirilmiştir (`dedupe=True`): aynı `title_dup_group`'tan ve birbirine çok benzeyen (TF-IDF kosinüs ≥ 0,7) ürünlerin yalnızca en yüksek skorlusu listelenir.\n\nCanlı mod: kullanıcının train'de bildiği tüm ürünler (label 0 ve 1) önerilerden çıkarılmıştır. "
       "Skor ham kosinüs benzerliğidir. Validation hedefi yalnızca 'tam katalogdaki sırası' için gösterilir, kullanıcı seçiminde kullanılmamıştır.\n"]
for name, mask in groups:
    pool = [u for u in np.where(mask.reindex(range(len(npos)), fill_value=False).to_numpy())[0] if npos[u] >= 3 and u in vc]
    u = int(rng.choice(pool))
    liked = R.indices[R.indptr[u]:R.indptr[u+1]]
    recs_raw = cb.recommend_topk(u, k=10, seen_matrix=seen, mode="live")
    recs = cb.recommend_topk(u, k=10, seen_matrix=seen, mode="live", dedupe=True)
    full = cb.recommend_topk(u, k=cb.n_items, seen_matrix=seen, mode="offline", target_items=int(vc[u][0]))
    rank = [i for i, _ in full].index(int(vc[u][0])) + 1
    out += [f"## {name} — user_idx={u}\n", "**Beğendiği oyunlar (train, rating ≥ 4):**\n"]
    out += [f"- {title(i)} ({plat(i)})" for i in liked[:8]]
    out += ["", "**Önerilen ilk 10:**\n", "| # | Oyun | Platform | Skor |", "|---|---|---|---|"]
    out += [f"| {r} | {title(i)} | {plat(i)} | {s:.3f} |" for r, (i, s) in enumerate(recs, 1)]
    removed = [i for i, _ in recs_raw if i not in {j for j, _ in recs}]
    out += ["", f"Tekilleştirme (title_dup_group + TF-IDF benzerliği >= 0.7) ile ham listeden çıkarılan ürün sayısı: **{len(removed)}**" + (" (" + "; ".join(title(i)[:45] for i in removed) + ")" if removed else ""), ""]
    out += [f"Validation'da beğendiği oyun tam katalog sıralamasında **{rank}.** sırada: {title(vc[u][0])}\n"]

# Tercih formu örneği: başlıkta anahtar kelime geçen en popüler oyunlar
pop = np.asarray(R.sum(axis=0)).ravel()
def pick(word):
    m = items.title_clean.str.contains(word, case=False, regex=False).to_numpy()
    idx = np.where(m)[0]
    return int(idx[np.argmax(pop[idx])]) if len(idx) else None
chosen = [x for x in (pick("Zelda"), pick("Call of Duty"), pick("Mario Kart")) if x is not None]
recs_raw = cb.recommend_from_items(chosen, k=10)
recs = cb.recommend_from_items(chosen, k=10, dedupe=True)
removed = [i for i, _ in recs_raw if i not in {j for j, _ in recs}]
out += ["## Yeni kullanıcı — tercih formu (cold-start)\n", "**Seçilen oyunlar:**\n"] + [f"- {title(i)} ({plat(i)})" for i in chosen]
out += ["", "**Önerilen ilk 10:**\n", "| # | Oyun | Platform | Skor |", "|---|---|---|---|"]
out += [f"| {r} | {title(i)} | {plat(i)} | {s:.3f} |" for r, (i, s) in enumerate(recs, 1)]
out += ["", f"Tekilleştirme ile çıkarılan ürün sayısı: **{len(removed)}**" + (" (" + "; ".join(title(i)[:45] for i in removed) + ")" if removed else "")]
(ROOT / "results/example_recommendations_cb.md").write_text("\n".join(out) + "\n", encoding="utf-8")
print("\n".join(out))
