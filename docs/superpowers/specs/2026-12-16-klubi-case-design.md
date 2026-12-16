# Klubi Analytics Case: Design

## Intent
Deliver the Klubi Analytics Engineer (intern) case so the evaluator sees "this person thinks in product and business": decisions, who uses each output, and what value it creates. Rigorous analysis stays the foundation, but the spotlight is on applications and actionable insights. Deadline: 1-2 days. Language: Portuguese.

## Goals
- Cover every task in the README: exploration, data quality, feature engineering, statistics, application, >=3 charts, insight synthesis.
- Three applications in one website: what-if simulator, student segmentation with an action plan per profile, and risk alert.
- Public website on Vercel with the user's own domain. Public GitHub repo with a README (how to run + conclusions).

## Non-goals / anti-goals
- No Klubi-business section (user declined).
- No black-box models. Every model must be explainable in an interview.
- No backend server. No fragile multi-service deploys.
- Never claim causality from observational (and likely synthetic) data.

## Approaches considered
- **A. Static site + Python pipeline (chosen).** Python does the analysis and exports models and charts as JSON. HTML/JS runs everything in the browser. It works natively on Vercel, has no cold start, and is simple.
- B. Next.js + Python serverless API: heavier and slower to build, with no visible gain.
- C. Streamlit Cloud + Vercel landing page: two deploys, and the app sleeps when idle.

## Data decisions (key findings)
- `parental_education_level` = "None" is a real category (no formal education), not missing. Read with `keep_default_na=False`. Show the pitfall explicitly.
- `exam_score` is capped at 100 (48 students). Document the censoring. Clip predictions to [0, 100]. Check the residuals at the top.
- `gender = Other` has n=42. Report group comparisons with effect sizes and a small-sample caveat.
- Validate ranges (hours >= 0, sum of daily hours <= 24, attendance 0-100, ratings 1-10), duplicates, and IDs.
- State that the dataset is likely synthetic (a known Kaggle dataset) and what that implies.

## Derived features
Social-media bands, total screen time (social + netflix), sleep bands (<6, 6-8, >8), study bands, ordinal encodings (diet, internet, parental education), and a binary flag for at-risk students (score < 60).

## Statistics
Pearson + Spearman correlations, a heatmap, and OLS with standardized coefficients and 95% CI (statsmodels) to rank positive and negative influence. Group tests (gender, mental-health bands, part-time job) with effect sizes.

## Models (exported to JSON)
- Linear regression for the score: train/test split + 5-fold CV, R² and MAE. Benchmark against a random forest to justify keeping the simple model.
- Logistic regression for risk (<60): precision and recall, with a threshold chosen for the "school intervenes" use case.
- K-means on standardized habits, with k chosen by silhouette. Each cluster gets a name, a profile, and an action plan.

## Website (static, Plotly.js via CDN, charts exported from Python as Plotly JSON)
Tabs:
1. **Análise**: narrative, quality diagnosis, heatmap, a deep dive on study hours, band comparisons (boxplots), group differences, and insights/recommendations.
2. **Simulador "e se?"**: habit sliders, predicted score live, and the top 3 realistic habit changes ranked by gain. Each change is a bounded step, for example ±1h.
3. **Perfis**: cluster cards (size, mean habits, mean score, action). The user can enter their own habits and see which profile they fall into.
4. **Alerta de risco**: upload a CSV of new students (native file input) and get a ranked list by risk probability with the main driver for each. Includes a sample CSV.

## Repo layout
```
data/habitos_e_desempenho_estudantil.csv
notebooks/analise.ipynb        # narrative analysis
src/pipeline.py                # clean, features, stats, models, export to site/data/*.json
site/index.html, app.js, style.css, data/*.json
requirements.txt, README.md, vercel.json (root = site/)
```
`pipeline.py` contains one `assert`-based self-check: the JS prediction equals the sklearn prediction for sample rows (verified via exported test vectors).

## Left to builder
Visual style details, exact band cutoffs (justified by the distribution), and the cluster names.
