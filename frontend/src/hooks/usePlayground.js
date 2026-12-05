/**
 * src/hooks/usePlayground.js
 * Manages live Playground form state and submission.
 */
import { useState } from 'react'
import { analyzeTexts } from '../lib/api'

export function usePlayground() {
  const [result, setResult]   = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError]     = useState(null)

  /**
   * @param {string} rawInput — textarea value (one comment per line or batch blob)
   */
  async function analyze(rawInput) {
    setError(null)
    setResult(null)

    // Split on newlines; treat the entire blob as one text if no newlines
    const texts = rawInput
      .split('\n')
      .map(t => t.trim())
      .filter(Boolean)

    if (texts.length === 0) {
      setError('Please enter at least one comment.')
      return
    }

    setLoading(true)
    try {
      const data = await analyzeTexts(texts)
      setResult(data)
    } catch (err) {
      setError(err.message)
    } finally {
      setLoading(false)
    }
  }

  function reset() {
    setResult(null)
    setError(null)
  }

  return { result, loading, error, analyze, reset }
}
