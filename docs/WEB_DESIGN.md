# Web tier - design notes

The front end is deliberately designed to **not** read as AI-generated, and to present dense research
results calmly at a Masters-grade standard. This records the decisions so future edits stay consistent.

## What we avoided (researched AI "tells", 2026)
- **Old AI slop:** purple/indigo gradients, `bg-clip-text` gradient headings, a centered hero followed by
  three identical rounded shadow cards, the same radius+shadow on everything, glassmorphism/glow, emoji
  icons, single font weight, filler marketing copy.
- **New AI slop (late 2026):** cream/beige backgrounds, rusty-orange accents, large italic serif type, and
  decorative news-style tickers. These have themselves become the default "AI" look, so we steer clear.

Sources: codexdesign.io/guides/ai-ui-design-tells · 925studios.co/blog/ai-slop-web-design-guide ·
falia.co/en/insights/web-design/spot-ai-built-website · uxpin.com dashboard design principles.

## The chosen direction - "scientific instrument"
- **Palette:** cool near-monochrome on a soft off-white (not cream). One functional accent (deep slate-blue).
  Colour is used only to *encode data* (the four approaches keep one consistent colour each, in the readouts,
  chart and table). Up/down deltas use a restrained green/red distinct from the series palette.
- **Typography:** system sans for text; **monospaced tabular numerals for every price and metric** - the
  signature of a serious quant/finance tool and a deliberate counter to default-Inter slop.
- **Structure over decoration:** hairline rules instead of heavy shadows, generous whitespace, a left-aligned
  terminal-style equity rail (not pill tabs), data tables with best-in-column marked subtly (accent tint, not
  a green fill). Low text - numbers and structure carry the meaning.
- **Honesty baked in:** persistence is labelled "the benchmark to beat"; the indicator effect (Model B vs A)
  is stated plainly even when negative - matching the research framing.

## Files & contract
- `static/index.html`, `static/style.css` (design system with CSS variables), `static/app.js` (vanilla JS,
  no build step; Chart.js v2 vendored locally).
- Consumes the Flask API unchanged: `/api/stocks`, `/api/performance/<sym>`, `/api/forecast/<sym>`.
- Verified at 1280px and 390px with Playwright (no JS console errors). The live forecast panel requires the
  TensorFlow backend (works in the deployed/Colab-grade environment).

## Verifying after edits
Run the app (`python app.py`), or for a backend-free visual check, inject sample data via `window.NGX_DEMO`
and screenshot with Playwright at desktop + mobile widths before declaring a change done.
