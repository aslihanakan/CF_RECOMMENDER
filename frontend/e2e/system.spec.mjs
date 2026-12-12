import { test, expect } from 'playwright/test';
import { randomUUID } from 'node:crypto';

const API = (process.env.E2E_API_URL || 'http://127.0.0.1:8000').replace(/\/$/, '');
const cards = page => page.locator('.game-card');
const selections = page => page.locator('.chosen-list .chosen');
const recommendButton = page => page.getByRole('button', { name: /get (my )?recommendations/i });
const idOf = href => Number(href.split('/').at(-1));
const displayedCatalogLinks = page => page.locator('.all-grid .card-link').evaluateAll(links => links.map(link => link.getAttribute('href')));
async function expectCatalogPage(page, number, count = 30) {
  await expect(page.locator('.pagination button[aria-current="page"]')).toHaveText(String(number));
  await expect(page.locator('.pagination-wrap p')).toContainText('Showing ' + ((number - 1) * 30 + 1) + '–');
  await expect(page.locator('.all-grid .game-card')).toHaveCount(count);
}
async function expectCatalogTitleMatch(page, keyword) {
  await expect(page.getByRole('heading', { name: 'Search results', exact: true })).toBeVisible();
  await expect.poll(async () => {
    const titles = await page.locator('.all-grid .game-card h3').allTextContents();
    return titles.length > 0 && titles.every(title => title.toLowerCase().includes(keyword.toLowerCase()));
  }, { message: 'Rendered results should match ' + keyword }).toBe(true);
}

const pathIs = (response, path, method = 'GET') =>
  response.url().startsWith(API + '/') &&
  new URL(response.url()).pathname === path &&
  response.request().method() === method;
const waitAPI = (page, path, method) =>
  page.waitForResponse(r => pathIs(r, path, method), { timeout: 30_000 });
const newUser = () => ({ username: 'e2e_' + randomUUID().replaceAll('-', '').slice(0, 16), password: 'E2e-' + randomUUID() });

async function expectSuccessful(response) {
  expect(response.ok(), `HTTP ${response.status()} at ${response.url()}`).toBe(true);
}

async function preferences(page) {
  await page.goto('/preferences');
  await expect(page.locator('.select-button').first()).toBeVisible();
}

async function addGames(page, count) {
  for (let i = 0; i < count; i++) {
    const button = page.getByRole('button', { name: 'Select game', exact: true }).first();
    await expect(button).toBeEnabled();
    const previousCount = await selections(page).count();
    await button.click();
    await expect(selections(page)).toHaveCount(previousCount + 1);
  }
}

async function assertRecommendations(page, responsePromise, selectedIDs) {
  const response = await responsePromise;
  await expectSuccessful(response);
  const result = await response.json();
  expect(result.source).toBe('hybrid');
  expect(result.items).toHaveLength(10);
  expect(new Set(result.items.map(g => g.item_idx)).size).toBe(10);
  expect(result.items.map(g => g.rank)).toEqual([1,2,3,4,5,6,7,8,9,10]);
  for (const game of result.items) {
    expect(game.item_type).toBe('game');
    expect(selectedIDs).not.toContain(game.item_idx);
    expect(Number.isFinite(game.score)).toBe(true);
    expect(game.score).toBeGreaterThanOrEqual(0);
    expect(game.score).toBeLessThanOrEqual(1);
  }
  await expect(page).toHaveURL(/\/recommendations$/);
  await expect(page.locator('.recommendation-card')).toHaveCount(10);
  const displayed = await page.locator('.recommendation-card .recommendation-poster').evaluateAll(links => links.map(link => Number(link.getAttribute('href').split('/').at(-1))));
  expect(displayed).toEqual(result.items.map(g => g.item_idx));
  await expect(page.locator('.recommendation-card .rank')).toHaveText(result.items.map(g => '#' + g.rank));
  return result;
}

async function register(page, user) {
  await page.goto('/register');
  await page.getByLabel('Username', { exact: true }).fill(user.username);
  await page.getByLabel('Password', { exact: true }).fill(user.password);
  const response = waitAPI(page, '/auth/register', 'POST');
  await page.getByRole('button', { name: 'Create account', exact: true }).click();
  await expectSuccessful(await response);
  await expect(page.getByRole('heading', { name: 'Welcome, ' + user.username })).toBeVisible();
}

async function logout(page) {
  await page.goto('/profile');
  const response = waitAPI(page, '/auth/logout', 'POST');
  await page.getByRole('button', { name: 'Sign out', exact: true }).click();
  await expectSuccessful(await response);
  await expect(page.locator('header').getByRole('link', { name: 'Sign in' })).toBeVisible();
}

async function login(page, user, password = user.password) {
  await page.goto('/login');
  await page.getByLabel('Username', { exact: true }).fill(user.username);
  await page.getByLabel('Password', { exact: true }).fill(password);
  const response = waitAPI(page, '/auth/login', 'POST');
  await page.getByRole('button', { name: 'Sign in', exact: true }).click();
  return response;
}

async function selectedIDs(page) {
  return page.locator('.game-card.selected .card-link').evaluateAll(links => links.map(link => Number(link.getAttribute('href').split('/').at(-1))));
}

// Tests use the real backend, catalog, model and SQLite database.
// Only E2E-09 (network outage) and E2E-17 (image failure) intercept requests.

test('E2E-01 | real backend health, ALS hybrid and protected API', async ({ request }) => {
  const res = await request.get(API + '/health');
  expect(res.ok()).toBe(true);
  const health = await res.json();
  expect(health.status).toBe('ok');
  expect(health.n_users).toBe(94745);
  expect(health.n_items).toBe(25610);
  expect(health.has_cf).toBe(true);
  expect(health.cf_model).toBe('ALS');
  expect(health.alpha).toBeCloseTo(0.8);
  expect((await request.get(API + '/me')).status()).toBe(401);
  expect((await request.get(API + '/me/recommendations?k=10')).status()).toBe(401);
});

test('E2E-02 | home navigation and selection limits (guest)', async ({ page }) => {
  await page.goto('/');
  await page.getByRole('link', { name: /find my (next game|games)/i }).click();
  await expect(page).toHaveURL(/\/preferences$/);
  await expect(recommendButton(page)).toBeDisabled();
  await addGames(page, 2);
  await expect(selections(page)).toHaveCount(2);
  await expect(recommendButton(page)).toBeDisabled();
  await addGames(page, 1);
  await expect(recommendButton(page)).toBeEnabled();
  await addGames(page, 2);
  await expect(selections(page)).toHaveCount(5);
  await expect(page.getByRole('button', { name: 'Select game', exact: true }).first()).toBeDisabled();
  await selections(page).first().getByRole('button', { name: /^Remove / }).click();
  await expect(selections(page)).toHaveCount(4);
  await expect(page.getByRole('button', { name: 'Select game', exact: true }).first()).toBeEnabled();
});

test('E2E-03 | guest search, real top 10, changed inputs and reload', async ({ page }) => {
  await preferences(page);
  await addGames(page, 3);
  const original = await selectedIDs(page);
  // Search the real API and select a new game, retaining existing selections.
  const search = waitAPI(page, '/items/search');
  await page.getByRole('textbox', { name: 'Search games', exact: true }).fill('zelda');
  await expectSuccessful(await search);
  await expect(page.getByRole('heading', { name: 'Search results' })).toBeVisible();
  const extra = page.locator('.game-card:not(.selected)').filter({ hasText: /zelda/i }).first();
  await expect(extra).toBeVisible();
  const extraID = idOf(await extra.locator('.card-link').getAttribute('href'));
  await extra.getByRole('button', { name: 'Select game', exact: true }).click();
  await expect(selections(page)).toHaveCount(4);
  const ids = [...original, extraID];
  const response = waitAPI(page, '/recommendations/from-items', 'POST');
  await recommendButton(page).click();
  await assertRecommendations(page, response, ids);
  expect((await response).request().postDataJSON()).toMatchObject({ item_idxs: ids, k: 10, dedupe: true, games_only: true });

  await page.getByRole('link', { name: 'Edit preferences' }).click();
  await selections(page).first().getByRole('button', { name: /^Remove / }).click();
  await expect(selections(page)).toHaveCount(3);
  const changed = waitAPI(page, '/recommendations/from-items', 'POST');
  await recommendButton(page).click();
  await assertRecommendations(page, changed, ids.slice(1));
  expect((await changed).request().postDataJSON().item_idxs).toEqual(ids.slice(1));
  await page.reload();
  await expect(page.locator('.summary-game')).toHaveCount(3);
  await expect(page.locator('.recommendation-card')).toHaveCount(10);
});

test('E2E-04 | registration, saved preferences, logout and relogin', async ({ page, request }) => {
  const user = newUser();
  await register(page, user);
  await preferences(page);
  await addGames(page, 3);
  const ids = await selectedIDs(page);
  const saved = waitAPI(page, '/me/preferences', 'PUT');
  const recommended = waitAPI(page, '/me/recommendations');
  await recommendButton(page).click();
  await expectSuccessful(await saved);
  expect((await saved).request().postDataJSON().item_idxs.sort((a,b)=>a-b)).toEqual([...ids].sort((a,b)=>a-b));
  await assertRecommendations(page, recommended, ids);

  const token = await page.evaluate(() => sessionStorage.getItem('gamerec-token'));
  const profile = await request.get(API + '/me', { headers: { Authorization: 'Bearer ' + token } });
  expect(profile.ok()).toBe(true);
  expect((await profile.json()).preferences.map(g => g.item_idx).sort((a,b)=>a-b)).toEqual([...ids].sort((a,b)=>a-b));
  await logout(page);
  expect((await request.get(API + '/me', { headers: { Authorization: 'Bearer ' + token } })).status()).toBe(401);
  await expectSuccessful(await login(page, user));
  await expect(page.getByRole('heading', { name: 'Welcome, ' + user.username })).toBeVisible();
  await expect(cards(page)).toHaveCount(3);
  const afterLogin = waitAPI(page, '/me/recommendations');
  await page.getByRole('link', { name: 'View recommendations' }).click();
  await assertRecommendations(page, afterLogin, ids);
});

test('E2E-05 | unsaved changes block stale recommendations, replacement saves', async ({ page }) => {
  await register(page, newUser());
  await preferences(page);
  await addGames(page, 3);
  const original = await selectedIDs(page);
  const initial = waitAPI(page, '/me/recommendations');
  await recommendButton(page).click();
  await assertRecommendations(page, initial, original);
  await page.getByRole('link', { name: 'Edit preferences' }).click();
  const removedTitle = await selections(page).first().locator('span').textContent();
  const removedCard = page.locator('.game-card.selected').filter({ has: page.getByRole('heading', { name: removedTitle, exact: true }) });
  const removedID = idOf(await removedCard.locator('.card-link').getAttribute('href'));
  await selections(page).first().getByRole('button', { name: /^Remove / }).click();
  await expect(recommendButton(page)).toBeDisabled();
  await page.locator('header').getByRole('link', { name: /For you/i }).click();
  await expect(page.getByRole('heading', { name: 'Your preferences have changed' })).toBeVisible();
  await expect(page.locator('.recommendation-card')).toHaveCount(0);
  await page.getByRole('link', { name: 'Choose more games' }).click();
  await expect(page.locator('.select-button').first()).toBeVisible();
  // Pick a different game rather than adding the removed one back.
  const options = page.locator('.game-card:not(.selected)');
  const candidate = options.filter({ hasNot: page.locator('.card-link[href="/games/' + removedID + '"]') }).first();
  const replacementID = idOf(await candidate.locator('.card-link').getAttribute('href'));
  await candidate.getByRole('button', { name: 'Select game', exact: true }).click();
  const ids = [...original.filter(id => id !== removedID), replacementID];
  const saved = waitAPI(page, '/me/preferences', 'PUT');
  const recommended = waitAPI(page, '/me/recommendations');
  await recommendButton(page).click();
  await expectSuccessful(await saved);
  expect((await saved).request().postDataJSON().item_idxs.sort((a,b)=>a-b)).toEqual([...ids].sort((a,b)=>a-b));
  await assertRecommendations(page, recommended, ids);
});

test('E2E-06 | wrong password and duplicate username handling', async ({ page }) => {
  const user = newUser();
  await register(page, user);
  await logout(page);
  expect((await login(page, user, 'wrong-password')).status()).toBe(401);
  await expect(page.getByRole('alert')).toBeVisible();
  await expect(page).toHaveURL(/\/login$/);
  await page.goto('/register');
  await page.getByLabel('Username', { exact: true }).fill(user.username);
  await page.getByLabel('Password', { exact: true }).fill(user.password);
  const duplicate = waitAPI(page, '/auth/register', 'POST');
  await page.getByRole('button', { name: 'Create account', exact: true }).click();
  expect((await duplicate).status()).toBe(409);
  await expect(page.getByRole('alert')).toBeVisible();
  await expect(page).toHaveURL(/\/register$/);
});

test('E2E-07 | catalog pagination, filtering, sorting, empty and detail', async ({ page }) => {
  await page.goto('/all-games');
  await expectCatalogPage(page, 1);
  const first = await displayedCatalogLinks(page);
  await page.getByRole('button', { name: 'Next', exact: true }).click();
  await expect(page).toHaveURL(/page=2/);
  await expectCatalogPage(page, 2);
  const second = await displayedCatalogLinks(page);
  expect(second.every(x => !first.includes(x))).toBe(true);
  const total = Number((await page.locator('.catalog-total strong').textContent()).replace(/[^0-9]/g, ''));
  expect(total).toBeGreaterThan(10000);
  const last = Math.ceil(total / 30);
  await page.getByRole('button', { name: String(last), exact: true }).click();
  await expect(page).toHaveURL(new RegExp('page=' + last + '$'));
  await expectCatalogPage(page, last, total % 30 || 30);
  await expect(page.getByRole('button', { name: 'Next', exact: true })).toBeDisabled();
  const input = page.getByRole('textbox', { name: 'Search all games' });
  await input.fill('minecraft');
  await expectCatalogTitleMatch(page, 'minecraft');
  await expect(page.getByRole('button', { name: 'Previous', exact: true })).toBeDisabled();
  await input.fill('');
  await expect(page.getByRole('heading', { name: 'All games', exact: true })).toBeVisible();
  await expectCatalogPage(page, 1);
  await page.getByRole('button', { name: 'PC', exact: true }).click();
  await expect(page.getByRole('button', { name: 'PC', exact: true })).toHaveAttribute('aria-pressed', 'true');
  await expect.poll(async () => {
    const platforms = await cards(page).locator('.platform').allTextContents();
    return platforms.length > 0 && platforms.every(t => t.trim() === 'PC');
  }).toBe(true);
  await page.getByRole('button', { name: 'All platforms', exact: true }).click();
  await expect(page.getByRole('button', { name: 'All platforms', exact: true })).toHaveAttribute('aria-pressed', 'true');
  await expectCatalogPage(page, 1);
  const sort = page.getByRole('combobox', { name: 'Sort games' });
  for (const value of ['price-low', 'price-high']) {
    await sort.selectOption(value);
    await expect(sort).toHaveValue(value);
    await expect.poll(async () => {
      const raw = await cards(page).locator('.card-bottom strong').allTextContents();
      const numbers = raw.filter(x => x !== 'Price unavailable').map(x => Number(x.replace(/[$,]/g, '')));
      return numbers.length > 1 &&
        numbers.every(Number.isFinite) &&
        numbers.every((n, i) => i === 0 || (value === 'price-low' ? numbers[i-1] <= n : numbers[i-1] >= n)) &&
        raw.slice(numbers.length).every(x => x === 'Price unavailable');
    }, { message: 'Displayed prices must be sorted ' + value + ' with missing prices last' }).toBe(true);
  }
  for (const forbidden of ['3rd Party AC Power Adapter', 'HTC VIVE Pro 2', 'New Sony Playstation 4 20th Anniversary Edition', 'zzzz_no_such_game_987654']) {
    // Reset to populated results so an old empty state cannot satisfy the next check.
    await input.fill('');
    await expect(page.getByRole('heading', { name: 'All games', exact: true })).toBeVisible();
    await expectCatalogPage(page, 1);
    await input.fill(forbidden);
    await expect(page.getByRole('heading', { name: 'No games found' })).toBeVisible();
    await expect(cards(page)).toHaveCount(0);
  }
  await input.fill('minecraft');
  await expectCatalogTitleMatch(page, 'minecraft');
  const title = await cards(page).first().locator('h3').textContent();
  const id = idOf(await cards(page).first().locator('.card-link').getAttribute('href'));
  const detail = waitAPI(page, '/items/' + id);
  await page.locator('.all-grid .card-link[href="/games/' + id + '"]').click();
  await expectSuccessful(await detail);
  await expect(page.getByRole('heading', { name: title, exact: true })).toBeVisible();
});

test('E2E-08 | My List persists, removes and remains independent of preferences', async ({ page }) => {
  await page.goto('/all-games');
  const first = cards(page).first();
  await expect(first).toBeVisible();
  const title = await first.locator('h3').textContent();
  await first.getByRole('button', { name: /^Add to My List:/ }).click();
  await page.locator('header').getByRole('link', { name: /My List/i }).click();
  await expect(cards(page)).toHaveCount(1);
  await expect(cards(page).locator('h3')).toHaveText(title);
  await page.reload();
  await expect(cards(page)).toHaveCount(1);
  await page.getByRole('textbox', { name: 'Search saved games' }).fill('zzzz_missing');
  await expect(page.getByText('No matching saved games.')).toBeVisible();
  await page.getByRole('textbox', { name: 'Search saved games' }).fill('');
  await cards(page).first().getByRole('button', { name: /^Remove from My List:/ }).click();
  await expect(page.getByRole('heading', { name: 'Your list is empty' })).toBeVisible();
  await preferences(page);
  await expect(selections(page)).toHaveCount(0);
});

test('E2E-09 | simulated network outage shows an error and retry recovers', async ({ page }) => {
  const pattern = url => url.origin === new URL(API).origin && url.pathname === '/recommendations/popular';
  await page.route(pattern, route => route.abort('failed'));
  await page.goto('/preferences');
  await expect(page.getByRole('heading', { name: 'Something went wrong' })).toBeVisible();
  await expect(recommendButton(page)).toBeDisabled();
  await page.unroute(pattern);
  const response = waitAPI(page, '/recommendations/popular');
  await page.getByRole('button', { name: 'Try again' }).click();
  await expectSuccessful(await response);
  await expect(page.locator('.select-button').first()).toBeVisible();
  await expect(page.getByRole('heading', { name: 'Something went wrong' })).toHaveCount(0);
});

test('E2E-10 | server rejects missing, duplicate and out-of-range preferences', async ({ request }) => {
  const user = newUser();
  const registration = await request.post(API + '/auth/register', { data: user });
  expect(registration.status()).toBe(201);
  const { token } = await registration.json();
  const headers = { Authorization: 'Bearer ' + token };
  const missing = await request.get(API + '/me/recommendations?k=10', { headers });
  expect(missing.status()).toBe(409);
  expect((await missing.json()).detail.code).toBe('preferences_required');
  const popular = await request.get(API + '/recommendations/popular?k=6&games_only=true');
  expect(popular.ok()).toBe(true);
  const ids = (await popular.json()).items.map(g=>g.item_idx);
  expect(ids).toHaveLength(6);
  for (const item_idxs of [[], ids.slice(0,2), ids, [ids[0],ids[0],ids[1]], [ids[0],ids[1],999999999]]) {
    const invalid = await request.put(API + '/me/preferences', { headers, data: { item_idxs } });
    expect(invalid.status()).toBe(422);
  }
  const profile = await request.get(API + '/me', { headers });
  expect(profile.ok()).toBe(true);
  expect((await profile.json()).preferences).toEqual([]);
});

test('E2E-11 | guest and account My Lists stay separate in one browser', async ({ page }) => {
  await page.goto('/all-games');
  await expect(cards(page).first()).toBeVisible();
  const guestTitle = await cards(page).first().locator('h3').textContent();
  await cards(page).first().getByRole('button', { name: /^Add to My List:/ }).click();
  const user = newUser();
  await register(page, user);
  await page.locator('header').getByRole('link', { name: /My List/i }).click();
  await expect(page.getByRole('heading', { name: 'Your list is empty' })).toBeVisible();
  await page.getByRole('link', { name: 'Explore all games' }).click();
  await expect(cards(page).nth(1)).toBeVisible();
  const accountTitle = await cards(page).nth(1).locator('h3').textContent();
  await cards(page).nth(1).getByRole('button', { name: /^Add to My List:/ }).click();
  await logout(page);
  await page.locator('header').getByRole('link', { name: /My List/i }).click();
  await expect(cards(page)).toHaveCount(1);
  await expect(cards(page).locator('h3')).toHaveText(guestTitle);
  await expectSuccessful(await login(page, user));
  await expect(page.getByRole('heading', { name: 'Welcome, ' + user.username })).toBeVisible();
  await page.locator('header').getByRole('link', { name: /My List/i }).click();
  await expect(cards(page)).toHaveCount(1);
  await expect(cards(page).locator('h3')).toHaveText(accountTitle);
});

// Additional regression and system scenarios.

test('E2E-12 | For You without preferences guides the guest to selection', async ({ page }) => {
  await page.goto('/recommendations');
  await expect(page.getByRole('heading', { name: 'Choose your favorite games first' })).toBeVisible();
  await expect(page.locator('.recommendation-card')).toHaveCount(0);
  await page.getByRole('link', { name: 'Choose games', exact: true }).click();
  await expect(page).toHaveURL(/\/preferences$/);
  await expect(selections(page)).toHaveCount(0);
  await expect(recommendButton(page)).toBeDisabled();
});

async function searchAndPickThree(page, query) {
  const response = waitAPI(page, '/items/search');
  await page.getByRole('textbox', { name: 'Search games', exact: true }).fill(query);
  await expectSuccessful(await response);
  const matching = cards(page).filter({ has: page.locator('h3', { hasText: new RegExp(query, 'i') }) });
  await expect(page.getByRole('heading', { name: 'Search results' })).toBeVisible();
  await expect(matching.nth(2)).toBeVisible();
  for (let i = 0; i < 3; i++) {
    await matching.nth(i).getByRole('button', { name: 'Select game', exact: true }).click();
    await expect(selections(page)).toHaveCount(i + 1);
  }
  return selectedIDs(page);
}

test('E2E-13 | contrasting preferences exercise real personalized rankings', async ({ page }, testInfo) => {
  await preferences(page);
  const a = await searchAndPickThree(page, 'zelda');
  const first = waitAPI(page, '/recommendations/from-items', 'POST');
  await recommendButton(page).click();
  const resultA = await assertRecommendations(page, first, a);
  expect((await first).request().postDataJSON().item_idxs).toEqual(a);

  await page.getByRole('link', { name: 'Edit preferences' }).click();
  await expect(selections(page)).toHaveCount(3);
  for (let remaining = 2; remaining >= 0; remaining--) {
    await selections(page).first().getByRole('button', { name: /^Remove / }).click();
    await expect(selections(page)).toHaveCount(remaining);
  }
  const b = await searchAndPickThree(page, 'battlefield');
  expect(a.every(id => !b.includes(id))).toBe(true);
  const second = waitAPI(page, '/recommendations/from-items', 'POST');
  await recommendButton(page).click();
  const resultB = await assertRecommendations(page, second, b);
  expect((await second).request().postDataJSON().item_idxs).toEqual(b);

  const ranksA = resultA.items.map(g => g.item_idx);
  const ranksB = resultB.items.map(g => g.item_idx);
  await testInfo.attach('Contrasting preference rankings', {
    body: JSON.stringify({ zelda: { selected: a, ranks: ranksA }, battlefield: { selected: b, ranks: ranksB }, sharedRecommendations: ranksA.filter(id => ranksB.includes(id)).length }, null, 2),
    contentType: 'application/json',
  });
  // The two specific, disjoint franchise profiles should not yield identical
  // ordered lists. This is a sensitivity check, NOT a relevance/accuracy metric.
  expect(ranksA).not.toEqual(ranksB);
});

test('E2E-14 | same item cannot occupy two preference slots', async ({ page }) => {
  await preferences(page);
  const first = cards(page).first();
  const id = idOf(await first.locator('.card-link').getAttribute('href'));
  const toggle = first.locator('.select-button');
  await toggle.click();
  await expect(toggle).toHaveAttribute('aria-pressed', 'true');
  await expect(selections(page)).toHaveCount(1);
  await toggle.click();
  await expect(toggle).toHaveAttribute('aria-pressed', 'false');
  await expect(selections(page)).toHaveCount(0);
  await toggle.click();
  await expect(selections(page)).toHaveCount(1);
  await expect.poll(() => selectedIDs(page)).toEqual([id]);
  await first.locator('.card-link').click();
  await expect(page.getByRole('button', { name: 'Remove from preferences', exact: true })).toBeVisible();
  await page.getByRole('link', { name: 'View preferences', exact: true }).click();
  await expect(selections(page)).toHaveCount(1);
  await expect.poll(() => selectedIDs(page)).toEqual([id]);
});

test('E2E-15 | game detail adds and removes preferences across pages', async ({ page }) => {
  await page.goto('/all-games');
  await expect(cards(page).first()).toBeVisible();
  const first = cards(page).first();
  const title = await first.locator('h3').textContent();
  const href = await first.locator('.card-link').getAttribute('href');
  const response = waitAPI(page, '/items/' + idOf(href));
  await first.locator('.card-link').click();
  await expectSuccessful(await response);
  await page.getByRole('button', { name: 'Add to preferences', exact: true }).click();
  await expect(page.getByRole('button', { name: 'Remove from preferences', exact: true })).toBeVisible();
  await page.getByRole('link', { name: 'View preferences', exact: true }).click();
  await expect(selections(page)).toHaveCount(1);
  await expect(selections(page).first()).toContainText(title);
  await page.goto(href);
  await page.getByRole('button', { name: 'Remove from preferences', exact: true }).click();
  await expect(page.getByRole('button', { name: 'Add to preferences', exact: true })).toBeVisible();
  await page.getByRole('link', { name: 'View preferences', exact: true }).click();
  await expect(selections(page)).toHaveCount(0);
});

test('E2E-16 | nonexistent game and unknown page have safe error states', async ({ page }) => {
  const invalid = waitAPI(page, '/items/999999999');
  await page.goto('/games/999999999');
  expect((await invalid).status()).toBe(404);
  await expect(page.getByRole('alert')).toBeVisible();
  await expect(page.getByRole('heading', { name: 'Something went wrong' })).toBeVisible();
  await expect(page.locator('.detail')).toHaveCount(0);
  await page.getByRole('link', { name: 'Browse all games', exact: true }).click();
  await expect(page).toHaveURL(/\/all-games$/);
  await page.goto('/this-page-does-not-exist-e2e');
  await expect(page.getByRole('heading', { name: 'Page not found' })).toBeVisible();
  await page.getByRole('link', { name: 'Back to home' }).click();
  await expect(page).toHaveURL(/\/$/);
});

test('E2E-17 | unavailable cover has a working fallback', async ({ page, request }) => {
  const popular = await request.get(API + '/recommendations/popular?k=20&games_only=true');
  expect(popular.ok()).toBe(true);
  const game = (await popular.json()).items.find(g => g.image_url);
  expect(game).toBeTruthy();
  let blockedImages = 0;
  await page.route('**/*', async route => {
    if (route.request().resourceType() === 'image') {
      blockedImages++;
      await route.abort('failed');
    } else await route.continue();
  });
  await page.goto('/games/' + game.item_idx);
  await expect(page.getByRole('heading', { name: game.title, exact: true })).toBeVisible();
  await expect(page.locator('.detail .cover-fallback')).toContainText('Cover unavailable');
  expect(blockedImages).toBeGreaterThan(0);
  await expect(page.getByRole('button', { name: 'Add to preferences', exact: true })).toBeEnabled();
  await page.getByRole('button', { name: 'Add to preferences', exact: true }).click();
  await expect(page.getByRole('button', { name: 'Remove from preferences', exact: true })).toBeVisible();
});

test('E2E-18 | separate accounts retain independent saved preferences', async ({ page, request }) => {
  const userA = newUser(), userB = newUser();
  await register(page, userA);
  await preferences(page);
  await addGames(page, 3);
  const idsA = await selectedIDs(page);
  const first = waitAPI(page, '/me/recommendations');
  await recommendButton(page).click();
  await assertRecommendations(page, first, idsA);
  await logout(page);

  await register(page, userB);
  await preferences(page);
  await expect(selections(page)).toHaveCount(0);
  for (let i = 3; i < 6; i++) {
    await cards(page).nth(i).getByRole('button', { name: 'Select game', exact: true }).click();
    await expect(selections(page)).toHaveCount(i - 2);
  }
  const idsB = await selectedIDs(page);
  expect(idsA.every(id => !idsB.includes(id))).toBe(true);
  const second = waitAPI(page, '/me/recommendations');
  await recommendButton(page).click();
  await assertRecommendations(page, second, idsB);
  // Compare actual persisted profile IDs, rather than cached UI data.
  const tokenB = await page.evaluate(() => sessionStorage.getItem('gamerec-token'));
  const profileB = await request.get(API + '/me', { headers: { Authorization: 'Bearer ' + tokenB } });
  expect(profileB.ok()).toBe(true);
  expect((await profileB.json()).preferences.map(g => g.item_idx).sort((a,b)=>a-b)).toEqual([...idsB].sort((a,b)=>a-b));
  await logout(page);

  await expectSuccessful(await login(page, userA));
  await expect(page.getByRole('heading', { name: 'Welcome, ' + userA.username })).toBeVisible();
  const tokenA = await page.evaluate(() => sessionStorage.getItem('gamerec-token'));
  const profileA = await request.get(API + '/me', { headers: { Authorization: 'Bearer ' + tokenA } });
  expect(profileA.ok()).toBe(true);
  expect((await profileA.json()).preferences.map(g=>g.item_idx).sort((a,b)=>a-b)).toEqual([...idsA].sort((a,b)=>a-b));
  const current = waitAPI(page, '/me/recommendations');
  await page.getByRole('link', { name: 'View recommendations' }).click();
  await assertRecommendations(page, current, idsA);
});

test('E2E-19 | invalid session token is rejected and cleared safely', async ({ page }) => {
  await page.goto('/');
  await page.evaluate(() => sessionStorage.setItem('gamerec-token', 'invalid-e2e-token'));
  const rejected = waitAPI(page, '/me');
  await page.reload();
  expect((await rejected).status()).toBe(401);
  await expect(page.locator('header').getByRole('link', { name: 'Sign in', exact: true })).toBeVisible();
  await expect.poll(() => page.evaluate(() => sessionStorage.getItem('gamerec-token'))).toBeNull();
  await page.goto('/profile');
  await expect(page.getByRole('heading', { name: 'Your game profile' })).toBeVisible();
  await expect(page.getByRole('heading', { name: /^Welcome,/ })).toHaveCount(0);
});

test('E2E-20 | preferences across three platform labels produce real recommendations', async ({ page }) => {
  await preferences(page);
  const entries = await cards(page).evaluateAll(nodes => nodes.map(node => ({
    id: Number(node.querySelector('.card-link').getAttribute('href').split('/').at(-1)),
    platform: node.querySelector('.platform').textContent.trim(),
  })));
  const distinct = new Map();
  for (const entry of entries) {
    if (entry.platform !== 'Platform unavailable' && !distinct.has(entry.platform)) distinct.set(entry.platform, entry.id);
  }
  expect(distinct.size).toBeGreaterThanOrEqual(3);
  const picks = [...distinct.entries()].slice(0,3);
  for (const [i, [, id]] of picks.entries()) {
    const card = cards(page).filter({ has: page.locator('.card-link[href="/games/' + id + '"]') });
    await card.getByRole('button', { name: 'Select game', exact: true }).click();
    await expect(selections(page)).toHaveCount(i + 1);
  }
  const ids = picks.map(([,id])=>id);
  const result = waitAPI(page, '/recommendations/from-items', 'POST');
  await recommendButton(page).click();
  await assertRecommendations(page, result, ids);
  await expect(page.locator('.taste-platforms .count-label')).toHaveCount(3);
  for (const [platform] of picks) {
    await expect(page.locator('.taste-platforms .count-label').filter({ hasText: platform + ' · 1' })).toBeVisible();
  }
});

test('E2E-21 | reload, browser back and forward preserve catalog page and guest choices', async ({ page }) => {
  await preferences(page);
  await addGames(page, 3);
  const ids = await selectedIDs(page);
  await page.locator('header').getByRole('link', { name: 'All Games', exact: true }).click();
  await expectCatalogPage(page, 1);
  await page.getByRole('button', { name: 'Next', exact: true }).click();
  await expect(page).toHaveURL(/page=2/);
  await expectCatalogPage(page, 2);
  const first = cards(page).first();
  const href = await first.locator('.card-link').getAttribute('href');
  await page.locator('.all-grid .card-link[href="' + href + '"]').click();
  await expect(page).toHaveURL(new RegExp(href + '$'));
  await expect(page.locator('.detail')).toBeVisible();
  await page.goBack();
  await expect(page).toHaveURL(/\/all-games\?page=2$/);
  await expectCatalogPage(page, 2);
  await expect(cards(page).first().locator('.card-link')).toHaveAttribute('href', href);
  await page.goForward();
  await expect(page).toHaveURL(new RegExp(href + '$'));
  await expect(page.locator('.detail')).toBeVisible();
  await page.reload();
  await expect(page.locator('.detail')).toBeVisible();
  await page.getByRole('link', { name: 'View preferences', exact: true }).click();
  await expect(selections(page)).toHaveCount(3);
  await expect(cards(page).locator('.select-button').first()).toBeVisible();
  await expect.poll(async () => (await selectedIDs(page)).sort((a,b)=>a-b)).toEqual([...ids].sort((a,b)=>a-b));
});

test('E2E-22 | measure real recommendation API response time', async ({ request }, testInfo) => {
  const popular = await request.get(API + '/recommendations/popular?k=3&games_only=true');
  expect(popular.ok()).toBe(true);
  const ids = (await popular.json()).items.map(g => g.item_idx);
  expect(ids).toHaveLength(3);
  const budget = Number(process.env.E2E_RECOMMENDATION_BUDGET_MS || 10000);
  expect(Number.isFinite(budget) && budget > 0).toBe(true);
  const samples = [];
  // Sequential round-trip measurements, including deserialization, on a warm local server.
  for (let i=0; i<3; i++) {
    const started = performance.now();
    const response = await request.post(API + '/recommendations/from-items', {
      data: { item_idxs: ids, k: 10, dedupe: true, games_only: true },
      timeout: 20000,
    });
    expect(response.ok()).toBe(true);
    const result = await response.json();
    samples.push(Math.round((performance.now() - started) * 100) / 100);
    expect(result.source).toBe('hybrid');
    expect(result.items).toHaveLength(10);
  }
  const summary = { samplesMs: samples, meanMs: Math.round(samples.reduce((a,b)=>a+b,0)/samples.length*100)/100, maxMs: Math.max(...samples), budgetMs: budget };
  await testInfo.attach('Recommendation response time', { body: JSON.stringify(summary,null,2), contentType: 'application/json' });
  console.log('E2E-22 timings:', JSON.stringify(summary));
  expect(summary.maxMs, 'Local demo response-time budget, not a production SLA').toBeLessThan(budget);
});
