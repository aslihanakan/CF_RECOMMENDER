# Content-Based Örnek Öneriler (Top-10)

Öneriler tekilleştirilmiştir (`dedupe=True`): aynı `title_dup_group`'tan ve birbirine çok benzeyen (TF-IDF kosinüs ≥ 0,7) ürünlerin yalnızca en yüksek skorlusu listelenir.

Canlı mod: kullanıcının train'de bildiği tüm ürünler (label 0 ve 1) önerilerden çıkarılmıştır. Skor ham kosinüs benzerliğidir. Validation hedefi yalnızca 'tam katalogdaki sırası' için gösterilir, kullanıcı seçiminde kullanılmamıştır.

## Düşük aktivite (3 etkileşim) — user_idx=91086

**Beğendiği oyunlar (train, rating ≥ 4):**

- Skyrim VR - PlayStation 4 (PlayStation 4)
- Rollercoaster Tycoon 9 Game Megapack (PC DVD) (PC)
- Nintendo Switch (Grey) (Nintendo Switch)

**Önerilen ilk 10:**

| # | Oyun | Platform | Skor |
|---|---|---|---|
| 1 | PlayStation VR - Skyrim Bundle [Discontinued] | PlayStation 4 | 0.356 |
| 2 | RollerCoaster Tycoon 3 Platinum - Mac | Mac | 0.265 |
| 3 | Rollercoaster Tycoon: Joyride - PlayStation 4 Standard Edition | PlayStation 4 | 0.250 |
| 4 | RollerCoaster Tycoon Gold Edition: RollerCoaster Tycoon / Loopy Landsc | PC | 0.236 |
| 5 | Rollercoaster Tycoon 2: Triple Thrill Pack [Download] | PC | 0.232 |
| 6 | Nintendo Switch Console Gray Joy-Con | Nintendo Switch | 0.226 |
| 7 | RollerCoaster Tycoon 2: Time Twister Expansion Pack - PC | PC | 0.217 |
| 8 | Rollercoaster Tycoon 3 - PC | PC | 0.209 |
| 9 | Roller Coaster Tycoon 1,2,3 (3-pack) | PC | 0.205 |
| 10 | The Elder Scrolls V: Skyrim - Nintendo Switch [Digital Code] | Nintendo Switch | 0.204 |

Tekilleştirme (title_dup_group + TF-IDF benzerliği >= 0.7) ile ham listeden çıkarılan ürün sayısı: **0**

Validation'da beğendiği oyun tam katalog sıralamasında **17125.** sırada: Xbox Elite Wireless Controller Series 2 – Black

## Orta aktivite (4-6) — user_idx=62553

**Beğendiği oyunlar (train, rating ≥ 4):**

- Sega Megadrive Ultimate Collection (essentials) /ps3 (Legacy Systems)
- Nintendo Wii/Wii U Remote Plus Controller - Bowser (Japanese Version) (Legacy Systems)
- Nintendo Wii/Wii U Remote Plus Controller - Toad (Japanese Version) (Legacy Systems)
- Nintendo Wii Remote Plus, Yoshi (Legacy Systems)
- Need For Speed Standard Edition - Xbox One Digital Code (Xbox One)

**Önerilen ilk 10:**

| # | Oyun | Platform | Skor |
|---|---|---|---|
| 1 | Wii Remote Plus (Red) | Legacy Systems | 0.535 |
| 2 | Nintendo Wii Remote Plus, Gold (Zelda Edition) | Legacy Systems | 0.485 |
| 3 | Official Nintendo Wii/Wii U Remote Plus Controller and Nunchuk Nunchuc | Legacy Systems | 0.377 |
| 4 | Nintendo Remote Plus, Luigi - Nintendo Wii | Legacy Systems | 0.372 |
| 5 | VIPITH Nunchuk Controller for Nintendo Wii Wii U (Black) | Legacy Systems | 0.354 |
| 6 | Wii Remote Plus - Red | Legacy Systems | 0.352 |
| 7 | Nintendo Wii Remote Plus, Black - Bulk packing by Nintendo | Video Games | 0.327 |
| 8 | BELPAIR Wii Motion Plus Adapter Sensor Tracking for Nintendo Wii Remot | Legacy Systems | 0.324 |
| 9 | Insten Black Wrist Strap Compatible With Nintendo Wii Remote Control / | Legacy Systems | 0.309 |
| 10 | REDGO 2X Motion Plus Adapter Sensor for Nintendo Wii Wii U Remote Cont | Legacy Systems | 0.309 |

Tekilleştirme (title_dup_group + TF-IDF benzerliği >= 0.7) ile ham listeden çıkarılan ürün sayısı: **2** (Remote Plus, Mario - Nintendo Wii; Nintendo Wii Remote Plus - Pink)

Validation'da beğendiği oyun tam katalog sıralamasında **3683.** sırada: Joy-Con Strap Neon Green

## Yüksek aktivite (7+) — user_idx=57464

**Beğendiği oyunlar (train, rating ≥ 4):**

- Controller Gear Xbox One Controller Stand v2.0, Licensed Accessory Dis (Xbox One)
- Nintendo Mii Brawler Amiibo (Super Smash Bros. Series) For Wii U (Legacy Systems)
- Mayflash F300 Arcade Fight Stick Joystick for Switch, Xbox Series X, P (Legacy Systems)
- Nintendo Switch Pro Controller - Splatoon 2 Edition [Discontinued] (Nintendo Switch)
- Skull & Co. Skin, CQC and FPS Thumb Grip Set Joystick Cap Analog Stick (Nintendo Switch)
- Mcbazel Controller Airfoam Protective EVA Tough Storage Pouch Case Bag (Nintendo Switch)
- Younik NS Switch Screen Protector 0.25mm/9H Premium Tempered Glass Scr (Nintendo Switch)
- Gam3Gear Brook Super SW Converter for PS3 PS4 to Nintendo Switch Contr (PlayStation 4)

**Önerilen ilk 10:**

| # | Oyun | Platform | Skor |
|---|---|---|---|
| 1 | MASCARRY Replacement Shell Case for Switch Pro Controller, Super Switc | Nintendo Switch | 0.415 |
| 2 | Nintendo Switch Pro Controller | Nintendo Switch | 0.385 |
| 3 | Pro Controller Case For NS Switch - Younik Hard Shell Carrying Case fo | Nintendo Switch | 0.364 |
| 4 | Nintendo Switch Pro Controller - Splatoon 2 Edition | Nintendo Switch | 0.359 |
| 5 | Nintendo Switch™ Pro USB Controller Splatoon™ 3 Edition | Nintendo Switch | 0.356 |
| 6 | Nintendo Switch Pro Controller - Xenoblade Chronicles 2 Edition | Nintendo Switch | 0.347 |
| 7 | Nintendo Switch Pro Controller Monster Hunter Rise Edition - Switch | Nintendo Switch | 0.344 |
| 8 | MASCARRY Replacement Shell Case for Switch Pro Controller, Super Switc | Nintendo Switch | 0.307 |
| 9 | Nintendo Mii Swordfighter Amiibo (Super Smash Bros. Series) For Wii U | Legacy Systems | 0.300 |
| 10 | Skull & Co. Skin, CQC and FPS Thumb Grip Set Joystick Cap Analog Stick | Nintendo Switch | 0.289 |

Tekilleştirme (title_dup_group + TF-IDF benzerliği >= 0.7) ile ham listeden çıkarılan ürün sayısı: **1** (MASCARRY Replacement Shell Case for Switch Pr)

Validation'da beğendiği oyun tam katalog sıralamasında **22.** sırada: E-MODS GAMING Blue Carry Case EVA Hard Protective Case Bag for Nintend

## Yeni kullanıcı — tercih formu (cold-start)

**Seçilen oyunlar:**

- The Legend of Zelda: Breath of the Wild Master Edition - Nintendo Swit (Nintendo Switch)
- Call of Duty Ghosts - PS3 [Digital Code] (Legacy Systems)
- Mario Kart 8 Deluxe – Booster Course Pass - Nintendo Switch [Digital C (Game Genre of the Month)

**Önerilen ilk 10:**

| # | Oyun | Platform | Skor |
|---|---|---|---|
| 1 | Call of Duty: Ghosts | Video Games | 0.454 |
| 2 | The Legend of Zelda: Breath of the Wild - Explorer's Edition - Nintend | Nintendo Switch | 0.250 |
| 3 | Mario Kart 8 Deluxe (Nintendo Switch) (European Version) | Nintendo Switch | 0.235 |
| 4 | Etchimp Switch Case for Nintendo Switch and Switch OLED, Travel Switch | Nintendo Switch | 0.224 |
| 5 | Mario Kart 7 - 3DS [Digital Code] | Video Games | 0.205 |
| 6 | Hyrule Warriors: Age of Calamity and Hyrule Warriors: Age of Calamity  | Nintendo Switch | 0.201 |
| 7 | Mario Kart Live: Home Circuit -Mario Set - Nintendo Switch | Nintendo Switch | 0.196 |
| 8 | Nintendo Switch w/ Neon Blue & Neon Red Joy-Con + Mario Kart 8 Deluxe  | Nintendo Switch | 0.194 |
| 9 | Nintendo Mario Kart 8 Deluxe (European Version) | Nintendo Switch | 0.193 |
| 10 | Destiny Expansion II: House of Wolves - PS4 [Digital Code] | Game Genre of the Month | 0.191 |

Tekilleştirme ile çıkarılan ürün sayısı: **1** (Call Of Duty: Ghosts /xbox One)