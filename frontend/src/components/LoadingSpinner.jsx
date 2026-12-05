/**
 * src/components/LoadingSpinner.jsx
 * Full-width centered loading state used in both pages.
 */
import React from 'react'

export default function LoadingSpinner({ message = 'Loading…' }) {
  return (
    <div className="flex flex-col items-center justify-center py-20 gap-4">
      <div className="w-10 h-10 rounded-full border-4 border-blue-200 border-t-blue-600 animate-spin" />
      <p className="text-sm text-gray-500">{message}</p>
    </div>
  )
}
