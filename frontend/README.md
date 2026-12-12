# GameRec AI — Frontend

A desktop-first video game discovery interface for the Interdisciplinary Project.
Built with React, TypeScript and Vite, using a Midnight Purple gaming design.
Personalized recommendations are computed by the existing FastAPI backend using
the frozen hybrid model (80% ALS collaborative filtering, 20% content-based).

## Main features

- Home: featured games, popular games and a preview of up to three personalized recommendations.
- Explore: search the backend by game title.
- All Games: browse the generated game-only metadata snapshot, search, filter by platform,
  sort by title or dataset price, and paginate (30 cards per page).
- Preferences: select 3–5 different favorite games, then request up to 10 ranked recommendations.
- Accounts: register, sign in/out and persist preferences via the backend's SQLite account store.
- For You: show model-ranked recommendations and hide stale results when registered
  preferences have unsaved changes.
- My List: a browser-local bookmark list, separate from recommendation preferences.
- Game details: title, cover, platform, publisher/store and dataset price.

## Local setup (Windows / PowerShell)

Prerequisites: Python environment and backend dependencies installed according to
the repository's root README and README_BACKEND.md, the team's `data/` and
`saved_models/` folders, Node.js 24, npm, and the project repository.

Start the backend from the repository root in its activated Python environment:

```powershell
.\.venv\Scripts\Activate.ps1
$env:CF_CORS_ORIGINS = "http://localhost:5173"
python -m uvicorn api.main:app --reload
```

In a second terminal:

```powershell
cd frontend
npm ci
python scripts/build_catalog.py --input ../data/items.csv
npm run dev
```

Open <http://localhost:5173>. Backend documentation: <http://127.0.0.1:8000/docs>.
Verify <http://127.0.0.1:8000/health> reports ALS and alpha 0.8. The catalog must
be generated after cloning because it is intentionally gitignored; regenerate
when the dataset or filter rules change. If dependencies/catalog already exist
and are unchanged, installation and generation are not needed again.

The frontend API base defaults to `http://127.0.0.1:8000`; set `VITE_API_URL` in
a local environment file if necessary, and configure backend CORS accordingly.

## API integration

| Method | Endpoint | Frontend purpose |
|---|---|---|
| GET | /recommendations/popular | Popular and featured games |
| GET | /items/search | Search games by title |
| GET | /items/{item_idx} | Game details |
| POST | /recommendations/from-items | Guest recommendations (k=10, games_only and dedupe enabled) |
| POST | /auth/register, /auth/login, /auth/logout | Account lifecycle |
| GET | /me | Current account and saved preferences |
| PUT | /me/preferences | Save 3–5 distinct game IDs |
| GET | /me/recommendations?k=10 | Account recommendations |

Home requests up to 24 popular games; Explore and the preference form request
30 and 20 respectively. The recommendation list preserves the model's rank order.
Ranking scores are not displayed as probabilities of liking a game. Authentication
uses Bearer tokens in sessionStorage for the local demo; the UI does not persist
passwords. The preference form uses a draft selection for signed-in users;
changes are committed to the server on save. My List is stored in localStorage,
keyed by guest/account username on the current browser, is not synchronized to
SQLite, and is not sent to the model.

## Catalog scope and limitations

All Games uses a browse-only metadata snapshot generated from `data/items.csv`.
The source dataset contains 25,610 product records; the frontend snapshot contains
10,829 records after game-category filtering, title deduplication, explicit
hardware/add-on rules and a second-pass review of suspicious products
(361 pages at 30 records per page). See [catalog-review.csv](docs/catalog-review.csv).
This is a heuristic filtering process, not an exhaustive manual annotation or a
guarantee of perfect classification. The backend's own item-type rules may differ;
the local snapshot does not replace the recommender or its training dataset.

The snapshot is loaded when visiting All Games; only the current page's cards
render and cover images lazy-load. Platform labels reflect dataset metadata
(including Legacy Systems), and prices are historical dataset values, not live
store offers. No purchases or checkout are implemented. Game images are loaded
from the dataset URLs with a fallback when missing/unavailable.

## Testing

From the frontend folder:

```powershell
npm run build
node --test tests/*.test.mjs
npx playwright install chromium
```

Run the E2E suite against the real frontend and backend using a separate SQLite
test database; follow [E2E setup](e2e/README.md).

```powershell
npx playwright test --headed
npx playwright show-report e2e/artifacts/report
```

Verified on 12 December 2026: production build succeeded, 17/17 frontend unit
tests passed, 22/22 Playwright system scenarios passed (19 browser scenarios,
3 API-level scenarios). The final run used one Chromium worker and took 1.3 minutes.
The three sequential local recommendation API measurements were 51.27, 35.36 and
32.43 ms (mean 39.69 ms, max 51.27 ms).
See [system test results](docs/system-test-results.md) for the scenario-level
results and measurement limits.

## Repository hygiene

Commit source, dependency manifests/lockfile, test scripts and documentation.
Do not commit `node_modules/`, `dist/`, local environment files,
`public/catalog.json`, Playwright reports/traces under `e2e/artifacts/`,
`data/`, `saved_models/` or SQLite files (including `app.db` and `app-e2e.db`).
