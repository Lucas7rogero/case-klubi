# Klubi Case Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Analysis pipeline + notebook + static 4-tab site (Análise, Simulador, Perfis, Alerta) deployable on Vercel.

**Architecture:** `src/pipeline.py` loads, cleans, engineers features, runs statistics, fits 3 models, and writes `site/data/*.json` (model params + Plotly figure JSON + insight numbers). The static site renders those files with Plotly.js and runs the models in plain JS.

**Tech Stack:** Python 3.13, pandas, numpy, scipy, statsmodels, scikit-learn, plotly, nbformat/nbconvert; HTML/CSS/vanilla JS, Plotly.js CDN.

**Spec:** `docs/superpowers/specs/2026-12-16-klubi-case-design.md`

## Global Constraints
- All user-facing text in Portuguese (pt-BR).
- Klubi palette: amber `#FFB73F` (hover `#FFC360`), ink `#1E2125`, content `#252A2D`, soft content `#545C64`, tonal bg `#FFF5E5`, tonal content `#8F5800`, link `#C97D00`, surface `#F0F0F2`. Fonts: Red Hat Display (headings), Inter (body), via Google Fonts.
- No Klubi logo, and no wording that implies the site is Klubi's own. Footer: "Case técnico — Analytics Engineer".
- Read the CSV with `keep_default_na=False`; "None" = "Sem escolaridade".
- Predictions are clipped to [0, 100].
- At-risk threshold: `exam_score < 60`.
- No backend. The site works when opened from a static server.

## Review Focus
1. Uploaded CSV with a missing column or text in a numeric field: show a clear pt-BR error naming the column; never crash silently. Test: `validateRows` in `site/app.js`, exercised by `site/selftest.html`.
2. Simulator sliders at bounds (study 0h, sleep 10h): recommendations must never suggest a value outside the data range.
3. Sum of daily hours > 24 in uploaded rows: flag the row and do not score it.
4. JS prediction drifts from the Python model: `pipeline.py` exports test vectors, and `selftest.html` asserts |diff| < 0.01.
5. Opening `index.html` via `file://` blocks fetch: README says to use `python -m http.server`; the site shows a hint if the fetch fails.

---

### Task 1: Pipeline (clean, features, stats, models, export)
**Files:** Create `src/pipeline.py`, `requirements.txt`, `.gitignore`; move CSV to `data/`.
**Produces:** `site/data/model.json` = `{features:[...], linreg:{intercept, coef{}, mean{}, std{}}, logreg:{...same, threshold}, kmeans:{centers, mean, std, features, profiles[{name, desc, action, n, score_mean, habits{}}]}, bounds{feat:[min,max]}, testvectors:[{x{}, score, risk}]}`; `site/data/charts.json` = `{id: plotlyFigureJSON}`; `site/data/insights.json` (quality report, correlation table, OLS table, group tests, metrics).
- [ ] Implement `load()`, `quality_report(df)`, `add_features(df)`, `stats(df)`, `fit_models(df)`, `charts(df, ...)`, `export()`.
- [ ] Self-check in `__main__`: assert no NaN after load, 1000 rows, "None" count == 91, and a manual linear formula equal to sklearn predict on 5 rows.
- [ ] Run `python src/pipeline.py`. Expected: prints metrics, writes 3 JSON files.

### Task 2: Notebook
**Files:** Create `notebooks/analise.ipynb` (built from a generator script and executed with nbconvert so outputs are saved). It imports functions from `src/pipeline.py`, adds the narrative in markdown, and shows the charts.
- [ ] Run `jupyter nbconvert --execute --to notebook --inplace notebooks/analise.ipynb`. Expected: no errors.

### Task 3: Site
**Files:** Create `site/index.html`, `site/style.css`, `site/app.js`, `site/selftest.html`, `site/exemplo_novos_alunos.csv`, `vercel.json`.
**Interfaces in app.js:** `predictScore(x)`, `predictRisk(x)`, `assignProfile(x)`, `recommend(x, k=3)`, `validateRows(rows) -> {ok:[], errors:[]}`, `parseCSV(text)`.
- [ ] Build the 4 tabs. Run `selftest.html` in the browser; all asserts are green.
- [ ] Visual check in Chrome (desktop + mobile width).

### Task 4: README + git
- [ ] README: pitch, live link placeholder, how to run, decisions, conclusions, limitations.
- [ ] `git init` and an initial commit (no push until the user says so).
