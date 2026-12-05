/**
 * src/components/StatCard.jsx
 * Responsive sentiment stat card — stacks on mobile, 3-across on desktop.
 *
 * Props:
 *   label    {string}  — e.g. "Positive"
 *   count    {number}  — raw count
 *   total    {number}  — used to compute percentage
 *   color    {string}  — "positive" | "negative" | "neutral"
 */
import React from 'react'

const COLOR_MAP = {
  positive: {
    bg:   'bg-green-50',
    border: 'border-green-200',
    text:  'text-green-700',
    bar:   'bg-green-500',
    dot:   'bg-green-500',
  },
  negative: {
    bg:   'bg-red-50',
    border: 'border-red-200',
    text:  'text-red-700',
    bar:   'bg-red-500',
    dot:   'bg-red-500',
  },
  neutral: {
    bg:   'bg-amber-50',
    border: 'border-amber-200',
    text:  'text-amber-700',
    bar:   'bg-amber-400',
    dot:   'bg-amber-400',
  },
}

export default function StatCard({ label, count, total, color }) {
  const c = COLOR_MAP[color] || COLOR_MAP.neutral
  const pct = total > 0 ? Math.round((count / total) * 100) : 0

  return (
    <div className={`card ${c.bg} ${c.border}`}>
      <div className="flex items-center justify-between mb-3">
        <div className="flex items-center gap-2">
          <span className={`w-2.5 h-2.5 rounded-full ${c.dot}`} />
          <span className="label-muted">{label}</span>
        </div>
        <span className={`text-2xl font-bold ${c.text}`}>{count.toLocaleString()}</span>
      </div>

      {/* Progress bar */}
      <div className="w-full h-1.5 bg-white rounded-full overflow-hidden">
        <div
          className={`h-full rounded-full transition-all duration-500 ${c.bar}`}
          style={{ width: `${pct}%` }}
        />
      </div>
      <p className={`mt-1.5 text-xs font-medium ${c.text}`}>{pct}% of total</p>
    </div>
  )
}
