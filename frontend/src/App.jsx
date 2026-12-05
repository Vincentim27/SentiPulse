/**
 * src/App.jsx
 * Root application component — manages tab routing between Dashboard and Playground.
 * No external router library needed: a single useState flag handles the two views.
 */
import React, { useState } from 'react'
import Navbar from './components/Navbar'
import DashboardPage from './pages/DashboardPage'
import PlaygroundPage from './pages/PlaygroundPage'

export default function App() {
  const [activeTab, setActiveTab] = useState('dashboard')

  return (
    <div className="min-h-screen flex flex-col bg-gray-50">
      <Navbar activeTab={activeTab} onTabChange={setActiveTab} />

      <main className="flex-1">
        {activeTab === 'dashboard' && <DashboardPage />}
        {activeTab === 'playground' && <PlaygroundPage />}
      </main>

      {/* Footer */}
      <footer className="border-t border-gray-200 py-4 text-center">
        <p className="text-xs text-gray-400">
          SentiPulse — AI Sentiment Intelligence · Built with React, FastAPI &amp; Gemini
        </p>
      </footer>
    </div>
  )
}
