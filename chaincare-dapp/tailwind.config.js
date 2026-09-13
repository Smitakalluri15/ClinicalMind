/** @type {import('tailwindcss').Config} */
export default {
  content: [
    "./index.html",
    "./src/**/*.{js,ts,jsx,tsx}",
  ],
  theme: {
    extend: {
      colors: {
        darkBg: "#030712", // slate-950 equivalent
        darkCard: "rgba(17, 24, 39, 0.7)", // slate-900 with transparency
        brandPurple: "#8b5cf6",
        brandIndigo: "#6366f1",
        brandGreen: "#10b981",
        brandCoral: "#f43f5e",
      },
      fontFamily: {
        sans: ["Outfit", "Inter", "system-ui", "sans-serif"],
      },
      backdropBlur: {
        xs: "2px",
      }
    },
  },
  plugins: [],
}
