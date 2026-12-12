"""Build a local browse-only catalog (not the recommendation engine).
Run from frontend: python scripts/build_catalog.py --input ../data/items.csv
"""
import argparse, csv, io, json, pathlib, re, zipfile, math
parser=argparse.ArgumentParser()
parser.add_argument('--input', default='../data/items.csv')
args=parser.parse_args()
path=pathlib.Path(args.input)
if path.suffix=='.zip':
    with zipfile.ZipFile(path) as z:
        with z.open('data/items.csv') as f:
            rows=list(csv.DictReader(io.TextIOWrapper(f,encoding='utf-8-sig')))
else:
    with path.open(encoding='utf-8-sig',newline='') as f:
        rows=list(csv.DictReader(f))
# Category labels in the source data are noisy. Only exclude explicit
# hardware/merchandise phrases, not ambiguous words such as "case", "mouse",
# "wheel", "console", or "bundle" by themselves.
exclude = re.compile(
    r'\b(?:expansion pack|season pass|dlc|add[- ]?on|downloadable content|gift card|amiibo|membership|controllers?|console bundle'
    r'|adapters?|adaptors?|chargers?|charging dock|power supply|power cord|usb (?:cable|microphone|keyboard)|av cables?|scart|'
    r'screen protectors?|tempered glass|(?:carrying|carry|travel|protective|game card|replacement) case|travel pouch|memory card|'
    r'console stand|console system|console with|\d+gb console|dvd remote control|media remote control|'
    r'accessor(?:y|ies)|cooling fan|laser lens cleaner|cartridge cleaner|kickstand replacement|protective dock shield|'
    r'wireless (?:stereo |gaming )?headset|true wireless headset|action figure|toy figure|premium action figure|'
    r'plush|throw blanket|christmas ornament|replacement portal base|replacement orange cymbal|expansion pak|'
    r'portable hard shell|hard shell travel|gripcase|elite strap with battery|hand grip|hunting grip)\b', re.I)
# Additional reviewed titles where a hardware-only product lacks an unambiguous phrase.
reviewed_non_games = {
    'Nintendo Switch Mario Choose One Bundle',
    '40 Years Of The Amazing Spider-Man',
    '40 Years of X-Men: The Complete Collection',
    'Bridge to Terabithia [Blu-ray]',
    'Bond 50: The Complete 22 Film Collection [Blu-ray]',
    'The Punisher / Punisher: War Zone - Double Feature [Blu-ray]',
    "Little Shop of Horrors: The Director's Cut + Theatrical (BD) [Blu-ray]",
    'American Assassin [Blu-ray]',
    'Borderlands 2 Original Soundtrack',
    'Nintendo DS: Mario Kart Bundle - Electric Blue',
    'PlayStation Move Starter Bundle',
    'Wii Stand (RVL-017)',
    'AV Gold-plated Cable [RETROBIT]',
    'Official Wii Speak Microphone',
    'Creative Sound Blaster Recon3D THX USB External Sound Enhancer for PC, PS3, XBOX 360 and Mac - SB1300',
    'Taito Project Diva Hatsune Miku Sakura 2020 Version Figure, 7"',
    'Wii 5-In-1 Fitness Bundle',
    'Busjoy Stand for Nintendo Switch, Steam Deck, Switch OLED, Switch Lite, Animal Crossing Angle Adjustable Holder, Portable Foldable Non-Slip Bracket',
}
# Standalone expansions; retain complete-game bundles containing expansions.
standalone_expansion = re.compile(r'\b(?:expansion(?: pass| set| bundle)?|mission pack)\b', re.I)
base_game_bundle = re.compile(r'\b(?:complete|platinum edition|deluxe)\b|\b(?:game|.+?)\s+\+\s+.*expansion|\bincludes\b.*expansion', re.I)
# Second-pass review: exact item_idx values are stable for this dataset.
# Each group is grounded in the title and/or description_short. Do not use
# broad words like "PlayStation", "VR", "card", "bundle" or price as exclusions.
reviewed_ids = {
    "console_or_display": {6086, 7122, 8374, 9370, 9479, 10921, 11681, 12707, 15463, 19326, 23283, 24844},
    "hardware_or_accessory": {525, 5703, 6327, 6961, 7086, 7232, 8246, 8370, 8415, 9508, 9789, 10359, 11454, 11722, 12734, 13392, 14529, 15035, 16708, 17763, 22959, 23705, 23832, 25352},
    "physical_collectible_or_media": {10082, 11019, 11147, 11295, 12567, 13163, 13679, 13781, 14221, 14421, 14845, 15093, 15696, 20097, 25429},
    "packaging_only": {2704, 6490, 10067, 10643, 13470},
    "subscription_or_currency": {5627, 5916, 8504, 9384, 11649, 12389, 12660, 13812, 14071, 16731},
    "non_standalone_addon": {2911, 20270, 21874, 23809},
    "demo_or_trial": {6901, 7093, 7238, 7409, 7474, 7610, 12094, 12099, 13449, 13526, 15540},
}
reviewed_id_reasons = {idx: reason for reason, ids in reviewed_ids.items() for idx in ids}
# Reusable narrow patterns also catch other editions of explicitly non-game products.
extra_non_game = re.compile(
    r'\b(?:virtual reality system|console hardware bundle|visual memory unit|'
    r'collectible case for|box protector for|game time card|pre[- ]?paid time card|'
    r'\d+[- ]day (?:pre[- ]?paid )?(?:game )?time card|\d+[- ]month subscription|'
    r'game holder compatible|loose wired portal of power|nfc cards compatible|'
    r'trigger stops|trigger grips|mini arcade international version)\b'
    r'|^\s*(?:new\s+)?(?:sony\s+)?playstation\s+[345]\s+\d+\s*(?:gb|tb)\s+system'
    r'|^\s*nintendo switch[™®]?\s*[-–:]?\s*oled model'
    r'|\b(?:free demo|free trial)\b'
    r'|\bdemo\s*(?:\[download\]|[-–]\s*(?:xbox|playstation|pc))', re.I)
no_game_listing = re.compile(
    r'^\s*(?:product description\s*)?(?:no game\s*[-–:]\s*case and manual only|'
    r'box only\.\s*no game|this sale includes accessory only)', re.I)
def review_reason(r):
    if int(r['item_idx']) in reviewed_id_reasons:
        return reviewed_id_reasons[int(r['item_idx'])]
    if extra_non_game.search(r['title_clean']):
        return 'explicit_non_game_title'
    if no_game_listing.search(r.get('description_short', '')):
        return 'explicit_no_game_listing'
    return None

def is_game(r):
    title = r['title_clean']
    categories = [x.strip().lower() for x in r['categories'].split(',')]
    return ('games' in categories[1:] and title not in reviewed_non_games
            and not exclude.search(title) and not review_reason(r)
            and (not standalone_expansion.search(title) or bool(base_game_bundle.search(title))
                 or title.startswith('Hyrule Warriors: Age of Calamity and Hyrule Warriors: Age of Calamity ')))
def text(v):
    return v if v and v.lower() not in ('nan','none','null') else None
def price(r):
    try:
        p=float(r['price_filled'])
        return p if r['has_price']=='1' and math.isfinite(p) and p>=0 else None
    except (ValueError,TypeError): return None
seen=set(); result=[]
for r in rows:
    if not is_game(r): continue
    group=text(r['title_dup_group']) or r['parent_asin']
    if group in seen: continue
    seen.add(group)
    result.append(dict(item_idx=int(r['item_idx']),parent_asin=r['parent_asin'],title=r['title_clean'],item_type='game',platform=text(r['sub_category']),store=text(r['store']),price=price(r),image_url=text(r['image_url'])))
out=pathlib.Path(__file__).resolve().parents[1]/'public'/'catalog.json'
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps(result,ensure_ascii=False,separators=(',',':')),encoding='utf-8')
print(f'{len(result):,} browse-only catalog games -> {out}')
