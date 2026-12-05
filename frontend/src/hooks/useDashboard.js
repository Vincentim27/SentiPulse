/**
 * src/hooks/useDashboard.js
 * Fetches and caches the latest weekly dashboard data.
 * Re-fetches every 5 minutes in the background (silent refresh).
 */
import { useState, useEffect, useCallback } from 'react'
import { fetchLatestDashboard } from '../lib/api'

const REFRESH_INTERVAL_MS = 5 * 60 * 1000  // 5 minutes

export function useDashboard() {
  const [data, setData]       = useState(null)
  const [loading, setLoading] = useState(true)
  const [error, setError]     = useState(null)

  const load = useCallback(async (silent = false) => {
    if (!silent) setLoading(true)
    setError(null)
    try {
      const result = await fetchLatestDashboard()
      setData(result)
    } catch (err) {
      setError(err.message)
    } finally {
      if (!silent) setLoading(false)
    }
  }, [])

  useEffect(() => {
    load()
    const interval = setInterval(() => load(true), REFRESH_INTERVAL_MS)
    return () => clearInterval(interval)
  }, [load])

  return { data, loading, error, refetch: () => load() }
}
