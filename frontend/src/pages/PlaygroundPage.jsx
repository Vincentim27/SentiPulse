/**
 * src/pages/PlaygroundPage.jsx
 * Feature 2 — Live Comment Playground (Stateless Sandbox)
 *
 * Layout (mobile-first):
 *   • Textarea: paste one comment per line or a large batch blob
 *   • Analyze button (shows spinner while loading)
 *   • On result: stat cards + donut chart + executive summary + prediction table
 *   • Reset button to start a new analysis
 *
 * Nothing is saved to Supabase — this is a fully stateless sandbox.
 */
import React, { useState, useRef } from 'react'
import { usePlayground } from '../hooks/usePlayground'
import StatCard from '../components/StatCard'
import SentimentChart from '../components/SentimentChart'
import ExecutiveSummaryCard from '../components/ExecutiveSummaryCard'
import PredictionTable from '../components/PredictionTable'
import LoadingSpinner from '../components/LoadingSpinner'
import ErrorBanner from '../components/ErrorBanner'

const PLACEHOLDER = `Paste one comment per line, or drop in a full batch:

This product completely transformed our workflow. Absolutely love it.
The app crashes every time I try to export a file. Very frustrating.
It's decent — nothing exceptional but it works for basic needs.`

export default function PlaygroundPage() {
  const [input, setInput] = useState('')
  const { result, loading, error, analyze, reset } = usePlayground()
  const textareaRef = useRef(null)

  function handleSubmit(e) {
    e.preventDefault()
    analyze(input)
  }

  function handleReset() {
    setInput('')
    reset()
    textareaRef.current?.focus()
  }

  // Count non-empty lines to show the user how many texts will be analyzed
  const lineCount = input.split('\n').filter(l => l.trim()).length

  return (
    <div className="max-w-5xl mx-auto px-4 sm:px-6 py-6 sm:py-10 space-y-6">

      {/* Page header */}
      <div>
        <h1 className="text-2xl sm:text-3xl font-bold text-gray-900 leading-tight">
          Live Playground
        </h1>
        <p className="text-sm text-gray-500 mt-1">
          Paste comments below and get instant ANN predictions + Gemini analysis.
          Results are <strong>not</strong> saved to the database.
        </p>
      </div>

      {/* Input form */}
      <form onSubmit={handleSubmit} className="card space-y-4">
        <div>
          <label
            htmlFor="comment-input"
            className="label-muted block mb-2"
          >
            Comments / Feedback (one per line)
          </label>
          <textarea
            id="comment-input"
            ref={textareaRef}
            value={input}
            onChange={e => setInput(e.target.value)}
            placeholder={PLACEHOLDER}
            rows={8}
            disabled={loading}
            className={[
              'w-full rounded-xl border border-gray-200 bg-gray-50',
              'px-4 py-3 text-sm text-gray-800 font-mono leading-relaxed',
              'resize-y min-h-[140px]',
              'focus:outline-none focus:ring-2 focus:ring-blue-500 focus:border-transparent',
              'disabled:opacity-50 disabled:cursor-not-allowed',
              'placeholder:text-gray-400 placeholder:font-sans',
            ].join(' ')}
          />
          {input.trim() && (
            <p className="mt-1.5 text-xs text-gray-400">
              {lineCount} text{lineCount !== 1 ? 's' : ''} detected
            </p>
          )}
        </div>

        <div className="flex flex-col sm:flex-row gap-3">
          <button
            type="submit"
            disabled={loading || !input.trim()}
            className="btn-primary"
          >
            {loading ? (
              <>
                <span className="w-4 h-4 rounded-full border-2 border-white border-t-transparent animate-spin" />
                Analyzing…
              </>
            ) : (
              <>▶ Analyze</>
            )}
          </button>

          {(result || input) && (
            <button
              type="button"
              onClick={handleReset}
              disabled={loading}
              className="btn-primary bg-gray-100 text-gray-700 hover:bg-gray-200"
            >
              ↺ Reset
            </button>
          )}
        </div>
      </form>

      {/* Loading */}
      {loading && (
        <LoadingSpinner message="Running ANN inference + Gemini analysis…" />
      )}

      {/* Error */}
      {error && !loading && (
        <ErrorBanner message={error} onDismiss={() => reset()} />
      )}

      {/* Results */}
      {result && !loading && (
        <>
          {/* Info banner */}
          <div className="rounded-xl bg-blue-50 border border-blue-200 px-4 py-3 flex items-center gap-3">
            <span className="text-blue-500 shrink-0">ℹ</span>
            <p className="text-sm text-blue-700">
              Analyzed <strong>{result.total}</strong> text{result.total !== 1 ? 's' : ''}.
              Results are displayed only — nothing was saved to the database.
            </p>
          </div>

          {/* Stat cards */}
          <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
            <StatCard
              label="Positive"
              count={result.positive_count}
              total={result.total}
              color="positive"
            />
            <StatCard
              label="Negative"
              count={result.negative_count}
              total={result.total}
              color="negative"
            />
            <StatCard
              label="Neutral"
              count={result.neutral_count}
              total={result.total}
              color="neutral"
            />
          </div>

          {/* Chart */}
          <SentimentChart
            positive={result.positive_count}
            negative={result.negative_count}
            neutral={result.neutral_count}
          />

          {/* Gemini executive summary */}
          <ExecutiveSummaryCard summary={result.gemini_summary} compact />

          {/* Per-text predictions */}
          <PredictionTable predictions={result.predictions} />
        </>
      )}
    </div>
  )
}
