/**
 * src/components/PredictionTable.jsx
 * Responsive table / stacked-card list of ANN prediction results.
 * On mobile: each row becomes a stacked card.
 * On sm+: a proper scrollable table.
 *
 * Props:
 *   predictions  {PredictionResult[]}
 */
import React, { useState } from 'react'

const BADGE = {
  Positive: 'badge-positive',
  Negative: 'badge-negative',
  Neutral:  'badge-neutral',
}

const PAGE_SIZE = 10

export default function PredictionTable({ predictions }) {
  const [page, setPage] = useState(0)
  if (!predictions || predictions.length === 0) return null

  const totalPages = Math.ceil(predictions.length / PAGE_SIZE)
  const slice = predictions.slice(page * PAGE_SIZE, (page + 1) * PAGE_SIZE)

  return (
    <div className="card">
      <div className="flex items-center justify-between mb-4">
        <div>
          <h3 className="section-title">Prediction Results</h3>
          <p className="label-muted">{predictions.length} texts analyzed</p>
        </div>
      </div>

      {/* Mobile: stacked cards */}
      <div className="sm:hidden space-y-3">
        {slice.map((p, i) => (
          <div key={i} className="rounded-xl border border-gray-100 bg-gray-50 p-3">
            <div className="flex items-center justify-between mb-1.5">
              <span className={BADGE[p.sentiment_label] || 'badge-neutral'}>
                {p.sentiment_label}
              </span>
              <span className="text-xs text-gray-400 font-mono">
                {(p.confidence * 100).toFixed(1)}%
              </span>
            </div>
            <p className="text-sm text-gray-700 line-clamp-3 leading-snug">
              {p.raw_text}
            </p>
          </div>
        ))}
      </div>

      {/* Desktop: table */}
      <div className="hidden sm:block overflow-x-auto rounded-xl border border-gray-100">
        <table className="w-full text-sm">
          <thead className="bg-gray-50 text-gray-500 uppercase text-xs tracking-wide">
            <tr>
              <th className="px-4 py-3 text-left w-8">#</th>
              <th className="px-4 py-3 text-left">Text</th>
              <th className="px-4 py-3 text-left w-28">Label</th>
              <th className="px-4 py-3 text-right w-24">Confidence</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-gray-100">
            {slice.map((p, i) => (
              <tr key={i} className="hover:bg-gray-50 transition-colors">
                <td className="px-4 py-3 text-gray-400 font-mono text-xs">
                  {page * PAGE_SIZE + i + 1}
                </td>
                <td className="px-4 py-3 text-gray-700 max-w-sm">
                  <span className="line-clamp-2 leading-snug">{p.raw_text}</span>
                </td>
                <td className="px-4 py-3">
                  <span className={BADGE[p.sentiment_label] || 'badge-neutral'}>
                    {p.sentiment_label}
                  </span>
                </td>
                <td className="px-4 py-3 text-right font-mono text-xs text-gray-500">
                  {(p.confidence * 100).toFixed(1)}%
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {/* Pagination */}
      {totalPages > 1 && (
        <div className="flex items-center justify-between mt-4">
          <button
            onClick={() => setPage(p => Math.max(0, p - 1))}
            disabled={page === 0}
            className="text-sm text-blue-600 disabled:text-gray-300 hover:underline font-medium"
          >
            ← Previous
          </button>
          <span className="text-xs text-gray-400">
            Page {page + 1} of {totalPages}
          </span>
          <button
            onClick={() => setPage(p => Math.min(totalPages - 1, p + 1))}
            disabled={page === totalPages - 1}
            className="text-sm text-blue-600 disabled:text-gray-300 hover:underline font-medium"
          >
            Next →
          </button>
        </div>
      )}
    </div>
  )
}
