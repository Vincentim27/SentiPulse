/**
 * src/components/SentimentChart.jsx
 * Responsive donut / bar chart showing sentiment distribution.
 * Uses Recharts — mobile-first with ResponsiveContainer.
 */
import React from 'react'
import {
  PieChart, Pie, Cell, Tooltip, Legend, ResponsiveContainer,
} from 'recharts'

const COLORS = {
  Positive: '#16a34a',
  Negative: '#dc2626',
  Neutral:  '#d97706',
}

const RADIAN = Math.PI / 180
function CustomLabel({ cx, cy, midAngle, innerRadius, outerRadius, percent }) {
  if (percent < 0.05) return null
  const r = innerRadius + (outerRadius - innerRadius) * 0.5
  const x = cx + r * Math.cos(-midAngle * RADIAN)
  const y = cy + r * Math.sin(-midAngle * RADIAN)
  return (
    <text x={x} y={y} fill="white" textAnchor="middle" dominantBaseline="central"
      className="text-xs font-semibold" fontSize={12}>
      {`${(percent * 100).toFixed(0)}%`}
    </text>
  )
}

export default function SentimentChart({ positive, negative, neutral }) {
  const data = [
    { name: 'Positive', value: positive },
    { name: 'Negative', value: negative },
    { name: 'Neutral',  value: neutral  },
  ].filter(d => d.value > 0)

  if (data.length === 0) return null

  return (
    <div className="card">
      <h3 className="section-title">Sentiment Distribution</h3>
      <p className="label-muted mb-4">Share of Positive · Negative · Neutral</p>
      <ResponsiveContainer width="100%" height={260}>
        <PieChart>
          <Pie
            data={data}
            cx="50%"
            cy="50%"
            innerRadius="40%"
            outerRadius="70%"
            paddingAngle={3}
            dataKey="value"
            labelLine={false}
            label={CustomLabel}
          >
            {data.map(entry => (
              <Cell key={entry.name} fill={COLORS[entry.name] || '#6b7280'} />
            ))}
          </Pie>
          <Tooltip
            formatter={(value, name) => [`${value.toLocaleString()} posts`, name]}
            contentStyle={{ borderRadius: '0.75rem', border: '1px solid #e5e7eb', fontSize: 13 }}
          />
          <Legend
            iconType="circle"
            iconSize={9}
            formatter={v => <span className="text-sm text-gray-700">{v}</span>}
          />
        </PieChart>
      </ResponsiveContainer>
    </div>
  )
}
