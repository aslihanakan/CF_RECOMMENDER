# GameRec AI — System Test Results

**Execution date:** 12 December 2026  
**Scope:** Frontend, backend API, account persistence, recommendation integration,
catalog navigation, UI error handling, and a basic local performance check.  
**Evidence:** Developer's actual Windows PowerShell build, Node test and Playwright
terminal outputs supplied in the project conversation. This summary records the
reported run; it is not an exported Playwright report.

## 1. Test environment

- Windows, Node.js 24, React + TypeScript + Vite 8.4.2
- Playwright 1.57.0, Chromium, headed mode, 1 worker, 0 retries
- Frontend: http://localhost:5173; FastAPI: http://127.0.0.1:8000
- ALS + content-based hybrid; alpha = 0.8 (verified by E2E-01)
- Source catalog: 94,745 users and 25,610 products; separate frontend snapshot:
  10,829 game records
- E2E setup specifies a separate SQLite database (app-e2e.db) for disposable accounts.
- Real API/model responses were used; network and image failures were intentionally
  simulated only in E2E-09 and E2E-17.

## 2. Summary

| Validation layer | Passed | Failed | Result |
|---|---:|---:|---|
| TypeScript and production build | — | — | PASS |
| Frontend unit tests (Node.js) | 17 | 0 | PASS |
| Browser-based system scenarios | 19 | 0 | PASS |
| API-level system scenarios | 3 | 0 | PASS |
| **Total automated frontend/system scenarios** | **39** | **0** | **PASS** |

The final Playwright run reported **22 passed (1.3m)**. Backend/model test results
are tracked separately by the respective team members and are not included in
the 39 total above.

## 3. Final Playwright run

| ID | Scenario | Duration | Result |
|---|---|---:|---|
| E2E-01 | Backend health, ALS hybrid and protected API | 52 ms | PASS |
| E2E-02 | Home navigation and guest selection limits | 2.6 s | PASS |
| E2E-03 | Guest search, real top 10, changed inputs and reload | 3.6 s | PASS |
| E2E-04 | Registration, saved preferences, logout and relogin | 4.4 s | PASS |
| E2E-05 | Unsaved changes block stale recommendations; replacement saves | 3.7 s | PASS |
| E2E-06 | Wrong password and duplicate username | 3.1 s | PASS |
| E2E-07 | Catalog pagination, filtering, sorting, empty results and detail | 5.8 s | PASS |
| E2E-08 | My List persistence, removal and preference independence | 3.9 s | PASS |
| E2E-09 | Simulated network outage and retry recovery | 1.4 s | PASS |
| E2E-10 | Invalid, missing, duplicate and out-of-range preferences | 180 ms | PASS |
| E2E-11 | Guest and account My List isolation | 7.4 s | PASS |
| E2E-12 | For You without preferences | 1.4 s | PASS |
| E2E-13 | Contrasting preference profiles and personalized rankings | 4.1 s | PASS |
| E2E-14 | Duplicate selection prevention | 2.2 s | PASS |
| E2E-15 | Add/remove favorites from game detail | 5.3 s | PASS |
| E2E-16 | Nonexistent game and unknown route | 2.9 s | PASS |
| E2E-17 | Unavailable game cover fallback | 1.3 s | PASS |
| E2E-18 | Separate account preference persistence | 8.6 s | PASS |
| E2E-19 | Invalid token rejection and safe session clearing | 2.9 s | PASS |
| E2E-20 | Multiplatform preferences and real recommendations | 2.0 s | PASS |
| E2E-21 | Browser history, page reload and preference persistence | 6.8 s | PASS |
| E2E-22 | Real recommendation API response time | 147 ms | PASS |

The individual durations are taken from the test-runner output; the total duration
also includes runner and browser overhead.

## 4. Performance measurement (E2E-22)

The test sent three sequential HTTP POST requests to
/recommendations/from-items on the running local server, with three selected
game IDs and k=10. It measured the elapsed client-side round trip including JSON
decoding. The final run returned a hybrid result with ten items on every request.

| Sample | Response time |
|---|---:|
| 1 | 51.27 ms |
| 2 | 35.36 ms |
| 3 | 32.43 ms |
| **Mean** | **39.69 ms** |
| **Minimum** | **32.43 ms** |
| **Maximum** | **51.27 ms** |

The maximum was below the configured demo budget (10,000 ms).

The first full run reported a mean of 100.59 ms (116.98, 109.83 and 74.95 ms).
The difference between runs is reported as observed variability, not as an
algorithmic speedup. No model or service code was changed between the two runs.
These measurements represent local warm-server requests, not a load test,
cold-start benchmark, production SLA or percentile estimate.

## 5. Regression and initial failures

The first run passed 19/22 tests. E2E-07, E2E-14 and E2E-21 failed while the
tests read game cards before React had finished rendering the new catalog
page or preference list. Test synchronization was strengthened using rendered
page indicators and polling assertions; the assertions on distinct pages,
selection and navigation were preserved. No application code was changed in
this correction. All 22 scenarios passed in the next complete run.

## 6. Interpretation and reproducibility

The results verify behavior exercised by the defined scenarios, not exhaustive
correctness, recommendation accuracy, security or classification quality.
The 100% test-pass rate must not be confused with HR@10/NDCG@10 model accuracy.
The catalog tests validate known hardware exclusions rather than an exhaustive
classification audit. The contrasting-profile test verifies recommendation
sensitivity, not user relevance.

To regenerate the actual report, follow [E2E setup](../e2e/README.md) and run:

```powershell
npx playwright test --headed
npx playwright show-report e2e/artifacts/report
```

Generated reports and traces are intentionally not committed because they can
include disposable credentials or session tokens.
