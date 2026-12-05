/**
 * src/components/ErrorBanner.jsx
 * Dismissible error banner used for API errors in both pages.
 */
import React from 'react'

export default function ErrorBanner({ message, onDismiss }) {
  if (!message) return null
  return (
    <div className="rounded-xl bg-red-50 border border-red-200 px-4 py-3 flex items-start gap-3">
      <span className="text-red-500 mt-0.5 shrink-0">⚠</span>
      <p className="text-sm text-red-700 flex-1">{message}</p>
      {onDismiss && (
        <button
          onClick={onDismiss}
          className="text-red-400 hover:text-red-600 text-xs font-bold shrink-0"
          aria-label="Dismiss error"
        >
          ✕
        </button>
      )}
    </div>
  )
}
