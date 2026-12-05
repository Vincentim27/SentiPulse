/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,jsx}'],
  theme: {
    extend: {
      colors: {
        // SentiPulse brand palette
        positive: '#16a34a',   // green-600
        negative: '#dc2626',   // red-600
        neutral:  '#d97706',   // amber-600
        accent:   '#3b82f6',   // blue-500
      },
      fontFamily: {
        sans: ['-apple-system', 'Segoe UI', 'system-ui', 'sans-serif'],
      },
    },
  },
  plugins: [],
}
