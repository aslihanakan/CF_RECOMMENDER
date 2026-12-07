"""
src/item_types.py
=================
Katalog ürünlerini "game / accessory / console / other" olarak ayırır (öneride yalnızca oyun göstermek için).

Kaynaklar:
  1) items.csv `categories` ağacındaki etiketler (Amazon hiyerarşisi): 'Accessories', 'Games', 'Consoles', ...
  2) Başlıktaki anahtar kelimeler. Etiketler tek başına yetmez: ürünlerin yaklaşık %12'sinde (3.159) 'Accessories'/'Games'/'Consoles'
     etiketi yoktur ve etiketli 'Games' ürünlerinin arasında bile kumanda/kablo bulunur. Bu yüzden başlık kuralı da kullanılır.

Kural önceliği: accessory > console > other > game. 'game' = geri kalan her şey.
Bu bir sezgisel (heuristic) sınıflandırmadır; kesin değildir. Doğrulama için scripts/check_item_types.py örnek listeler basar.
"""
import re
import numpy as np
import pandas as pd

# Başlıkta geçtiğinde (etiketten bağımsız) aksesuar sayılan kesin ifadeler
_STRONG = (r"controllers?|gamepads?|joysticks?|thumb ?sticks?|thumb ?grips?|analog sticks?|cables?|chargers?|"
           r"charging (?:dock|station|cable|stand)|(?:ac|power|usb) adapt[eo]rs?|adapt[eo]rs?|memory cards?|headsets?|headphones?|"
           r"earbuds?|screen protectors?|tempered glass|skins?|silicone|faceplates?|decals?|stickers?|carrying case|travel case|"
           r"storage case|hard case|protective case|case for|case cover|cover for|batter(?:y|ies)|keyboards?|gaming mice|mousepads?|"
           r"steering wheels?|hdmi|usb|stylus|styli|microphones?|webcams?")
# Yalnızca etiketsiz ürünlerde uygulanan, daha geniş (ama oyun adlarıyla çakışma riski olan) ifadeler
_BROAD = (r"stands?|docks?|grips?|straps?|bags?|pouch|holders?|remotes?|sleeve|extension|replacement|compatible with|"
          r"cooling|lens|power supply|accessor(?:y|ies)|wireless|carrying|case|cover")
_CONSOLE = r"\bconsole\b"
_OTHER = (r"gift (?:code|card)|digital gift|redeem|mini figure|figure pack|amiibo|memberships?|subscriptions?|xbox live gold|"
          r"playstation plus|game pass|(?:psn|playstation network|eshop|xbox live) (?:card|points)|points card")

_RE_STRONG = re.compile(rf"\b(?:{_STRONG})\b")
_RE_BROAD = re.compile(rf"\b(?:{_BROAD})\b")
_RE_CONSOLE = re.compile(_CONSOLE)
_RE_OTHER = re.compile(rf"\b(?:{_OTHER})\b")
_CONSOLE_TOKENS = {"Consoles", "Microconsoles", "Standalone Hardware"}
_OTHER_TOKENS = {"Interactive Gaming Figures"}
TYPES = ("game", "accessory", "console", "other")


def classify_items(items: pd.DataFrame) -> np.ndarray:
    """items: item_idx sırasına göre `title_clean` ve `categories` sütunlarını içeren tablo. Döner: tür dizisi (str)."""
    tokens = items["categories"].fillna("").str.split(", ").apply(set)
    title = (items["title_clean"].fillna("").astype(str).str.lower()
             .str.replace(r"jewel cases?", " ", regex=True))             # "Jewel Case" = CD kutusu, aksesuar değil
    tag_acc = tokens.apply(lambda s: "Accessories" in s).to_numpy()
    tag_games = tokens.apply(lambda s: "Games" in s).to_numpy()
    tag_cons = tokens.apply(lambda s: bool(s & _CONSOLE_TOKENS)).to_numpy()
    tag_other = tokens.apply(lambda s: bool(s & _OTHER_TOKENS)).to_numpy()
    untagged = ~(tag_acc | tag_games | tag_cons)

    strong = title.apply(lambda t: bool(_RE_STRONG.search(t))).to_numpy()
    broad = title.apply(lambda t: bool(_RE_BROAD.search(t))).to_numpy()
    console_kw = title.apply(lambda t: bool(_RE_CONSOLE.search(t))).to_numpy()
    other_kw = title.apply(lambda t: bool(_RE_OTHER.search(t))).to_numpy()

    out = np.full(len(items), "game", dtype=object)
    out[tag_other | other_kw] = "other"
    out[tag_cons | (untagged & console_kw)] = "console"
    out[tag_acc | strong | (untagged & broad)] = "accessory"
    return out.astype(str)
