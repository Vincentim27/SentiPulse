/**
 * src/lib/api.js
 * Thin API client — all fetch calls to the FastAPI backend live here.
 * During development, Vite proxies /dashboard and /playground to localhost:8000.
 */

const BASE = import.meta.env.VITE_API_BASE_URL || ''

/**
 * GET /dashboard/latest
 * Returns the latest weekly summary and sentiment counts.
 * @returns {Promise<DashboardResponse>}
 */
export async function fetchLatestDashboard() {
  const res = await fetch(`${BASE}/dashboard/latest`)
  if (res.status === 404) {
    // Pipeline hasn't run yet — return a null sentinel
    return null
  }
  if (!res.ok) {
    const err = await res.json().catch(() => ({}))
    throw new Error(err.detail || `Dashboard fetch failed (${res.status})`)
  }
  return res.json()
}

/**
 * POST /playground/analyze
 * Runs live ANN + Gemini analysis on an array of text strings.
 * @param {string[]} texts
 * @returns {Promise<PlaygroundResponse>}
 */
export async function analyzeTexts(texts) {
  const res = await fetch(`${BASE}/playground/analyze`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ texts }),
  })
  if (!res.ok) {
    const err = await res.json().catch(() => ({}))
    throw new Error(err.detail || `Analysis failed (${res.status})`)
  }
  return res.json()
}
