/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        canvas: "#090b10",
        panel: "#11151d",
        border: "#202736",
        accent: "#38bdf8",
      },
    },
  },
  plugins: [],
};
