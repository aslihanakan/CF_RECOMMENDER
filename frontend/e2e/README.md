# GameRec AI — End-to-end system tests

The suite uses Playwright with Chromium, the real React/Vite frontend, FastAPI,
the frozen ALS + CB hybrid recommender and a separate SQLite database.
It does not modify frontend application code or backend code. Only E2E-09 (network outage) and E2E-17 (image load failure) deliberately interrupt requests; no model output is mocked.

## Windows / PowerShell

1. Stop any running backend (Ctrl+C in its terminal). In the project root:

```powershell
cd C:\Users\Hp\Desktop\CF_RECOMMENDER
.\.venv\Scripts\Activate.ps1
$env:CF_DB_PATH = "app-e2e.db"
$env:CF_CORS_ORIGINS = "http://localhost:5173"
python -m uvicorn api.main:app --port 8000
```

The file app-e2e.db is a separate persistent test database; the tests create disposable,
randomly named accounts. Do not use production or personal account data.
Do not delete or overwrite app.db.

2. In another terminal, keep the real frontend running:

```powershell
cd C:\Users\Hp\Desktop\CF_RECOMMENDER\frontend
npm run dev
```

3. In a third terminal, install the development dependency and Chromium once:

```powershell
cd C:\Users\Hp\Desktop\CF_RECOMMENDER\frontend
npm install --save-dev --save-exact playwright@1.57.0
npx playwright install chromium
npx playwright test --list
npx playwright test
```

View the HTML report:

```powershell
npx playwright show-report e2e/artifacts/report
```

For a visible browser, use `npx playwright test --headed`.
The tests run serially and independently using fresh browser contexts.
By default frontend is localhost:5173 and backend is 127.0.0.1:8000.
For other servers, set E2E_FRONTEND_URL and E2E_API_URL consistently with the
frontend's VITE_API_URL and backend CORS configuration.

After testing, stop uvicorn and run `Remove-Item Env:CF_DB_PATH -ErrorAction SilentlyContinue`
in the backend terminal before restarting it normally, so the original account database
is restored. Keep the test DB separate; do not commit it.

## Scenarios

| ID | Scope | Expected |
|---|---|---|
| E2E-01 | Real API health and authorization | ALS, alpha 0.8, protected endpoints require authorization |
| E2E-02 | Guest selection | Navigation, minimum 3, maximum 5, deselection |
| E2E-03 | Guest recommendation | Real search, 10 distinct games in backend rank order, selected IDs absent, changed request and reload |
| E2E-04 | Account lifecycle | Register, save, recommend, logout, revoke token, log in, persisted selections |
| E2E-05 | Preference update | Unsaved changes hide old recommendations, valid replacement saves |
| E2E-06 | Authentication negative | Wrong password and duplicate username rejected |
| E2E-07 | Catalog | Page 1/2/last, titles, platform, prices, known hardware exclusions, empty result, real detail |
| E2E-08 | My List | Save, reload, search, remove, not a model preference |
| E2E-09 | Error recovery | Simulated connection failure; actual API returns after retry |
| E2E-10 | API validation | Missing preferences, invalid counts, duplicates, invalid IDs |
| E2E-11 | My List storage isolation | Guest and account lists remain separate |
| E2E-12 | No preferences | For You routes the guest to selection without showing recommendations |
| E2E-13 | Contrasting profiles | Zelda and Battlefield selections yield distinct real ordered top-10 lists; record overlap |
| E2E-14 | Duplicate selection | Toggling one item cannot create duplicate preference slots |
| E2E-15 | Detail preference actions | Adding/removing from a detail page is reflected in the preference form |
| E2E-16 | Invalid URL | Missing item returns 404; unknown route has a safe not-found page |
| E2E-17 | Image failure | Deliberately blocked image shows fallback while preference actions work |
| E2E-18 | Account isolation | Two accounts retain their own preferences and results across logins |
| E2E-19 | Invalid token | Server rejects invalid credential and app clears session |
| E2E-20 | Multi-platform profiles | Three distinct platform labels from real popular games produce a valid top 10 |
| E2E-21 | Browser history | Back/forward and reload preserve page position and guest preferences |
| E2E-22 | Response time | Three real recommendation requests, record mean/max and check a configurable budget |

E2E-01, E2E-10 and E2E-22 are API-level system/contract/performance tests
included alongside 19 browser scenarios.
The strict hybrid and top-10 checks are appropriate for the current frozen model
and dataset, not general guarantees for all future datasets. Catalog exclusion
checks exercise known regressions, not exhaustive classification accuracy.
E2E-03 checks changed input and correct returned rankings, not that every preference
change must lead to different recommendations. E2E-13 explicitly tests two different
franchise profiles and reports list overlap; this is a sensitivity check, not accuracy.
E2E-20 requires three distinct platform labels in the actual popular response.
E2E-22 records three sequential warm-server round trips (including JSON decoding)
and uses a deliberately generous local demo budget of 10,000 ms by default.
Set `$env:E2E_RECOMMENDATION_BUDGET_MS = "5000"` to use a 5-second target.
Do not report this as a load test, cold-start time, or production SLA.
Actual values and failures appear in the HTML report.

## Verification status

On 12 December 2026, the developer ran the complete suite on Windows with the real
frontend and backend: 22/22 scenarios passed in 1.3 minutes. The 17 Node frontend
tests and production build also passed. See [system test results](../docs/system-test-results.md). Generated HTML report, failure screenshots and traces
are excluded from version control via e2e/.gitignore. They can contain disposable test
credentials, so do not publish traces or reports containing sensitive information.
