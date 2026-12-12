import { defineConfig, devices } from 'playwright/test';

export default defineConfig({
  testDir: './e2e',
  fullyParallel: false,
  workers: 1,
  retries: 0,
  timeout: 90_000,
  expect: { timeout: 20_000 },
  outputDir: './e2e/artifacts/results',
  reporter: [['list'], ['html', { open: 'never', outputFolder: './e2e/artifacts/report' }]],
  use: {
    ...devices['Desktop Chrome'],
    baseURL: process.env.E2E_FRONTEND_URL || 'http://localhost:5173',
    trace: 'retain-on-failure',
    screenshot: 'only-on-failure',
    actionTimeout: 20_000,
    navigationTimeout: 30_000,
  },
});
