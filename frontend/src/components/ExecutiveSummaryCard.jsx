/**
 * src/components/ExecutiveSummaryCard.jsx
 * Renders the Gemini structured summary in a clean card layout.
 * Handles both Dashboard (weekly) and Playground (live) contexts.
 *
 * Props:
 *   summary  {SentimentSummary}  — the parsed Gemini response object
 *   compact  {boolean}           — true = slightly tighter spacing (Playground)
 */
import React, { useState } from 'react'

function SectionRow({ icon, label, children }) {
  return (
    <div className="flex gap-3 py-3 border-b border-gray-100 last:border-0">
      <span className="mt-0.5 text-base select-none w-5 shrink-0 text-center">{icon}</span>
      <div className="min-w-0">
        <p className="label-muted mb-1">{label}</p>
        <p className="text-sm text-gray-800 leading-relaxed">{children}</p>
      </div>
    </div>
  )
}

export default function ExecutiveSummaryCard({ summary, compact = false }) {
  const [open, setOpen] = useState(true)

  if (!summary) return null
  const { what_is_good, negative_critique: nc } = summary

  return (
    <div className="card">
      <div className="flex items-center justify-between mb-1">
        <h3 className="section-title">Gemini Executive Summary</h3>
        <button
          onClick={() => setOpen(o => !o)}
          className="text-xs text-blue-600 hover:underline font-medium"
          aria-label={open ? 'Collapse summary' : 'Expand summary'}
        >
          {open ? 'Collapse' : 'Expand'}
        </button>
      </div>
      <p className="label-muted mb-4">AI-generated structured analysis · English</p>

      {open && (
        <div className={compact ? 'space-y-0' : ''}>
          {/* Positive highlight */}
          <div className="rounded-xl bg-green-50 border border-green-200 px-4 py-3 mb-4">
            <p className="label-muted text-green-700 mb-1">What Is Good</p>
            <p className="text-sm text-green-900 font-medium leading-relaxed">
              {what_is_good}
            </p>
          </div>

          {/* Negative critique — 4-point breakdown */}
          <div className="rounded-xl bg-red-50 border border-red-200 px-4 py-1 mb-2">
            <p className="label-muted text-red-700 py-3">Negative Critique</p>
            <SectionRow icon="🔍" label="Specific Issue">
              {nc.specific_issue}
            </SectionRow>
            <SectionRow icon="📊" label="Context">
              {nc.context}
            </SectionRow>
            <SectionRow icon="✅" label="Next Steps">
              {nc.next_steps}
            </SectionRow>
            <SectionRow icon="🎯" label="Priority">
              {nc.priority}
            </SectionRow>
          </div>
        </div>
      )}
    </div>
  )
}
