/**
 * src/pages/DashboardPage.jsx
 * Feature 1 — SentiPulse Executive Mini Dashboard
 *
 * Layout (mobile-first):
 *   • Header meta row: week date + source channel + total analyzed
 *   • 3 stat cards: Positive / Negative / Neutral (stacked on mobile, 3-col on md+)
 *   • Donut chart: sentiment distribution
 *   • Executive summary card: Gemini structured output
 *   • Refresh button
 */
import React from 'react'
import { useDashboard } from '../hooks/useDashboard'
import StatCard from '../components/StatCard'
import SentimentChart from '../components/SentimentChart'
import ExecutiveSummaryCard from '../components/ExecutiveSummaryCard'
import LoadingSpinner from '../components/LoadingSpinner'
import ErrorBanner from '../components/ErrorBanner'

function MetaPill({ label, value }) {
  return (
    <div className="inline-flex items-center gap-1.5 bg-gray-100 rounded-lg px-3 py-1.5">
      <span className="label-muted">{label}</span>
      <span className="text-sm font-semibold text-gray-800">{value}</span>
    </div>
  )
}

export default function DashboardPage() {
  const { data, loading, error, refetch } = useDashboard()

  return (
    <div className="max-w-5xl mx-auto px-4 sm:px-6 py-6 sm:py-10 space-y-6">

      {/* Page header */}
      <div className="flex flex-col sm:flex-row sm:items-end sm:justify-between gap-3">
        <div>
          <h1 className="text-2xl sm:text-3xl font-bold text-gray-900 leading-tight">
            Weekly Dashboard
          </h1>
          <p className="text-sm text-gray-500 mt-1">
            Latest Monday pipeline run — ANN predictions + Gemini executive summary
          </p>
        </div>
        <button
          onClick={refetch}
          disabled={loading}
          className="btn-primary sm:w-auto"
        >
          {loading ? (
            <>
              <span className="w-4 h-4 rounded-full border-2 border-white border-t-transparent animate-spin" />
              Refreshing…
            </>
          ) : (
            <>↻ Refresh</>
          )}
        </button>
      </div>

      {/* Loading */}
      {loading && !data && <LoadingSpinner message="Fetching latest weekly summary…" />}

      {/* Error */}
      {error && (
        <ErrorBanner
          message={error}
          onDismiss={refetch}
        />
      )}

      {/* No data yet */}
      {!loading && !error && data === null && (
        <div className="card text-center py-12">
          <p className="text-4xl mb-3">📊</p>
          <h2 className="text-lg font-semibold text-gray-800 mb-1">No data yet</h2>
          <p className="text-sm text-gray-500 max-w-sm mx-auto">
            The pipeline hasn't run yet. Trigger it manually with:
          </p>
          <code className="mt-3 inline-block bg-gray-100 text-gray-700 text-xs px-4 py-2 rounded-lg font-mono">
            python scripts/run_pipeline_now.py
          </code>
        </div>
      )}

      {/* Dashboard content */}
      {data && (
        <>
          {/* Meta row */}
          <div className="flex flex-wrap gap-2">
            <MetaPill label="Week of" value={data.week_start} />
            <MetaPill label="Source" value={data.source_channel} />
            <MetaPill label="Analyzed" value={data.total_analyzed.toLocaleString()} />
          </div>

          {/* Stat cards — 1 col mobile → 3 col md+ */}
          <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
            <StatCard
              label="Positive"
              count={data.positive_count}
              total={data.total_analyzed}
              color="positive"
            />
            <StatCard
              label="Negative"
              count={data.negative_count}
              total={data.total_analyzed}
              color="negative"
            />
            <StatCard
              label="Neutral"
              count={data.neutral_count}
              total={data.total_analyzed}
              color="neutral"
            />
          </div>

          {/* Chart */}
          <SentimentChart
            positive={data.positive_count}
            negative={data.negative_count}
            neutral={data.neutral_count}
          />

          {/* Gemini executive summary */}
          {data.gemini_summary ? (
            <ExecutiveSummaryCard summary={data.gemini_summary} />
          ) : (
            <div className="card bg-amber-50 border-amber-200">
              <p className="text-sm text-amber-700">
                Gemini summary is not available for this week's run.
              </p>
            </div>
          )}
        </>
      )}
    </div>
  )
}
