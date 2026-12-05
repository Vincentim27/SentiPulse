/**
 * src/components/Navbar.jsx
 * Top navigation bar — mobile-first, responsive.
 */
import React from 'react'

export default function Navbar({ activeTab, onTabChange }) {
  const tabs = [
    { id: 'dashboard', label: 'Dashboard' },
    { id: 'playground', label: 'Live Playground' },
  ]

  return (
    <header className="sticky top-0 z-30 bg-white border-b border-gray-200 shadow-sm">
      <div className="max-w-5xl mx-auto px-4 sm:px-6">
        <div className="flex items-center justify-between h-14 sm:h-16">
          {/* Brand */}
          <div className="flex items-center gap-2">
            <span className="text-blue-600 text-xl font-bold tracking-tight">
              Senti<span className="text-gray-900">Pulse</span>
            </span>
            <span className="hidden sm:inline text-xs text-gray-400 font-medium">
              AI Sentiment Intelligence
            </span>
          </div>

          {/* Tab switcher */}
          <nav className="flex gap-1 bg-gray-100 rounded-xl p-1">
            {tabs.map(tab => (
              <button
                key={tab.id}
                onClick={() => onTabChange(tab.id)}
                className={[
                  'px-3 py-1.5 rounded-lg text-sm font-medium transition-all duration-150',
                  activeTab === tab.id
                    ? 'bg-white text-blue-600 shadow-sm'
                    : 'text-gray-500 hover:text-gray-800',
                ].join(' ')}
              >
                {tab.label}
              </button>
            ))}
          </nav>
        </div>
      </div>
    </header>
  )
}
