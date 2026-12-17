"""Pipeline da análise: lê o CSV, checa a qualidade, cria as variáveis, roda a estatística,
treina o modelo do simulador e grava os JSON que o site usa.

Uso: python src/pipeline.py
Gera: site/data/model.json, site/data/charts.json, site/data/insights.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import statsmodels.api as sm
from scipy import stats as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import cross_val_score, train_test_split

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "data" / "habitos_e_desempenho_estudantil.csv"
OUT = ROOT / "site" / "data"
SEED = 42
RISK_CUTOFF = 60  # abaixo de 60 conto como aluno em risco

# cores dos gráficos (paleta do site da Klubi)
AMBER, INK, SOFT, TONAL, BROWN, SURFACE = "#FFB73F", "#1E2125", "#545C64", "#FFF5E5", "#8F5800", "#F0F0F2"
pio.templates["klubi"] = go.layout.Template(layout=dict(
    font=dict(family="Inter, sans-serif", color=INK, size=13),
    title=dict(font=dict(family="Red Hat Display, sans-serif", size=17, color=INK), x=0, xanchor="left"),
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    colorway=[AMBER, INK, BROWN, "#C97D00", SOFT, "#FFCF81"],
    xaxis=dict(gridcolor=SURFACE, zerolinecolor=SURFACE, automargin=True),
    yaxis=dict(gridcolor=SURFACE, zerolinecolor=SURFACE, automargin=True),
    margin=dict(l=60, r=30, t=60, b=40), hoverlabel=dict(font_family="Inter"),
))
pio.templates.default = "klubi"

LABELS = {
    "study_hours_per_day": "Horas de estudo/dia", "social_media_hours": "Redes sociais (h/dia)",
    "netflix_hours": "Streaming (h/dia)", "attendance_percentage": "Frequência (%)",
    "sleep_hours": "Sono (h/noite)", "exercise_frequency": "Exercício (dias/sem)",
    "mental_health_rating": "Saúde mental (1-10)", "diet_quality_ord": "Qualidade da dieta",
    "internet_quality_ord": "Qualidade da internet", "parental_education_ord": "Escolaridade dos pais",
    "part_time_job_bin": "Trabalho meio período", "extracurricular_bin": "Extracurricular",
    "age": "Idade", "exam_score": "Nota",
}
ORD = {
    "diet_quality": {"Poor": 0, "Fair": 1, "Good": 2},
    "internet_quality": {"Poor": 0, "Average": 1, "Good": 2},
    "parental_education_level": {"None": 0, "High School": 1, "Bachelor": 2, "Master": 3},
}
PT = {"Female": "Feminino", "Male": "Masculino", "Other": "Outro", "None": "Sem escolaridade",
      "High School": "Ensino médio", "Bachelor": "Graduação", "Master": "Mestrado",
      "Poor": "Ruim", "Fair": "Regular", "Good": "Boa", "Average": "Média", "Yes": "Sim", "No": "Não"}

# Hábitos que entram no modelo do simulador. Deixei a dieta de fora: na regressão ela não teve
# efeito (p = 0,23) e o coeficiente saiu levemente negativo, então o simulador acabaria sugerindo
# piorar a dieta. Ela continua na parte de estatística.
HABITS = ["study_hours_per_day", "social_media_hours", "netflix_hours", "attendance_percentage",
          "sleep_hours", "exercise_frequency", "mental_health_rating"]
NUMERIC_ALL = HABITS + ["diet_quality_ord", "age", "internet_quality_ord", "parental_education_ord",
                        "part_time_job_bin", "extracurricular_bin"]
VALID_RANGES = {"age": (10, 100), "study_hours_per_day": (0, 24), "social_media_hours": (0, 24),
                "netflix_hours": (0, 24), "attendance_percentage": (0, 100), "sleep_hours": (0, 24),
                "exercise_frequency": (0, 7), "mental_health_rating": (1, 10), "exam_score": (0, 100)}


# --- carga e qualidade

def load(path: Path = CSV) -> pd.DataFrame:
    # Sem keep_default_na=False o pandas lê o texto "None" (pais sem escolaridade) como NaN.
    return pd.read_csv(path, keep_default_na=False, na_values=[""])


def quality_report(df: pd.DataFrame) -> dict:
    naive = pd.read_csv(CSV)  # leitura padrão, só para contar quantos viram NaN
    hours = df[["study_hours_per_day", "social_media_hours", "netflix_hours", "sleep_hours"]].sum(axis=1)
    out_of_range = {c: int(((df[c] < lo) | (df[c] > hi)).sum()) for c, (lo, hi) in VALID_RANGES.items()}
    return {
        "rows": len(df), "cols": df.shape[1],
        "dtypes": {c: str(t) for c, t in df.dtypes.items()},
        "missing_real": int(df.isna().sum().sum()),
        "missing_naive_parental": int(naive["parental_education_level"].isna().sum()),
        "none_parental": int((df["parental_education_level"] == "None").sum()),
        "duplicated_ids": int(df["student_id"].duplicated().sum()),
        "duplicated_rows": int(df.drop(columns="student_id").duplicated().sum()),
        "out_of_range": out_of_range,
        "max_daily_hours": float(hours.max()),
        "score_at_100": int((df["exam_score"] == 100).sum()),
        "study_zero": int((df["study_hours_per_day"] == 0).sum()),
        "gender_counts": df["gender"].value_counts().to_dict(),
        "describe": df.describe().round(2).to_dict(),
    }


# --- variáveis novas

def add_features(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["diet_quality_ord"] = d["diet_quality"].map(ORD["diet_quality"])
    d["internet_quality_ord"] = d["internet_quality"].map(ORD["internet_quality"])
    d["parental_education_ord"] = d["parental_education_level"].map(ORD["parental_education_level"])
    d["part_time_job_bin"] = (d["part_time_job"] == "Yes").astype(int)
    d["extracurricular_bin"] = (d["extracurricular_participation"] == "Yes").astype(int)
    d["screen_time"] = d["social_media_hours"] + d["netflix_hours"]
    # Faixas perto dos quartis, arredondadas para números fáceis de ler.
    d["faixa_redes"] = pd.cut(d["social_media_hours"], [-0.01, 1.5, 2.5, 3.5, 99],
                              labels=["até 1,5h", "1,5–2,5h", "2,5–3,5h", "3,5h+"])
    d["faixa_estudo"] = pd.cut(d["study_hours_per_day"], [-0.01, 2, 3, 4, 5, 99],
                               labels=["até 2h", "2–3h", "3–4h", "4–5h", "5h+"])
    d["faixa_sono"] = pd.cut(d["sleep_hours"], [0, 6, 7, 8, 24], labels=["<6h", "6–7h", "7–8h", "8h+"], right=False)
    d["faixa_saude_mental"] = pd.cut(d["mental_health_rating"], [0, 3, 7, 10], labels=["Baixa (1–3)", "Média (4–7)", "Alta (8–10)"])
    d["faixa_tela"] = pd.cut(d["screen_time"], [-0.01, 3, 5, 99], labels=["até 3h", "3–5h", "5h+"])
    d["em_risco"] = (d["exam_score"] < RISK_CUTOFF).astype(int)
    return d


# --- estatística

def cohen_d(a, b) -> float:
    a, b = np.asarray(a), np.asarray(b)
    sp = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    return float((a.mean() - b.mean()) / sp)


def eta_squared(groups) -> float:
    allv = np.concatenate(groups)
    ss_b = sum(len(g) * (g.mean() - allv.mean()) ** 2 for g in groups)
    return float(ss_b / ((allv - allv.mean()) ** 2).sum())


def stats(d: pd.DataFrame) -> dict:
    cols = NUMERIC_ALL + ["exam_score"]
    pearson = d[cols].corr()
    spearman = d[cols].corr(method="spearman")
    corr_table = []
    for c in NUMERIC_ALL:
        r, p = st.pearsonr(d[c], d["exam_score"])
        corr_table.append({"var": c, "label": LABELS[c], "pearson": round(r, 3), "p": float(p),
                           "spearman": round(float(spearman.loc[c, "exam_score"]), 3)})
    corr_table.sort(key=lambda r: -abs(r["pearson"]))

    # OLS com as variáveis padronizadas, para comparar os coeficientes entre si.
    X = d[NUMERIC_ALL]
    Xz = (X - X.mean()) / X.std()
    ols = sm.OLS(d["exam_score"], sm.add_constant(Xz)).fit()
    ci = ols.conf_int()
    ols_table = sorted([
        {"var": c, "label": LABELS[c], "beta": round(float(ols.params[c]), 2),
         "lo": round(float(ci.loc[c, 0]), 2), "hi": round(float(ci.loc[c, 1]), 2), "p": float(ols.pvalues[c])}
        for c in NUMERIC_ALL], key=lambda r: -abs(r["beta"]))

    # Diferença entre grupos: ANOVA, Kruskal-Wallis e eta² (com n = 1000 quase tudo dá p baixo).
    groups = {}
    for col, nome in [("gender", "Gênero"), ("faixa_saude_mental", "Saúde mental"),
                      ("part_time_job", "Trabalho meio período"), ("parental_education_level", "Escolaridade dos pais"),
                      ("faixa_sono", "Sono"), ("faixa_redes", "Redes sociais"), ("diet_quality", "Dieta"),
                      ("extracurricular_participation", "Extracurricular"), ("internet_quality", "Internet")]:
        gs = [g["exam_score"].values for _, g in d.groupby(col, observed=True)]
        f, p = st.f_oneway(*gs)
        kw = st.kruskal(*gs).pvalue
        means = d.groupby(col, observed=True)["exam_score"].agg(["mean", "count"]).round(1)
        groups[col] = {"nome": nome, "anova_p": float(p), "kruskal_p": float(kw), "eta2": round(eta_squared(gs), 4),
                       "means": {PT.get(str(k), str(k)): {"mean": float(v["mean"]), "n": int(v["count"])} for k, v in means.iterrows()}}
    mh = d["faixa_saude_mental"]
    groups["saude_mental_d"] = round(cohen_d(d.loc[mh == "Alta (8–10)", "exam_score"], d.loc[mh == "Baixa (1–3)", "exam_score"]), 2)

    # Inclinação simples de nota por hora de estudo.
    slope = float(np.polyfit(d["study_hours_per_day"], d["exam_score"], 1)[0])
    return {"pearson": pearson, "corr_table": corr_table, "ols_table": ols_table,
            "ols_r2": round(float(ols.rsquared), 3), "groups": groups, "study_slope": round(slope, 2)}


# --- modelo do simulador

def fit_models(d: pd.DataFrame) -> dict:
    X, y = d[HABITS], d["exam_score"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=SEED)

    lin = LinearRegression().fit(Xtr, ytr)
    pred = np.clip(lin.predict(Xte), 0, 100)
    rf = RandomForestRegressor(n_estimators=300, random_state=SEED, n_jobs=-1).fit(Xtr, ytr)
    metrics = {
        "linear": {"r2": round(r2_score(yte, pred), 3), "mae": round(mean_absolute_error(yte, pred), 2),
                   "cv_r2": round(float(cross_val_score(LinearRegression(), X, y, cv=5, scoring="r2").mean()), 3)},
        "forest": {"r2": round(r2_score(yte, rf.predict(Xte)), 3), "mae": round(mean_absolute_error(yte, rf.predict(Xte)), 2)},
    }
    lin = LinearRegression().fit(X, y)  # depois de avaliar, treino de novo com a base toda
    return {"lin": lin, "metrics": metrics, "rf_importance": dict(zip(HABITS, rf.feature_importances_.round(3)))}


# --- gráficos (Plotly, exportados em JSON para o site)

def figures(d: pd.DataFrame, s: dict) -> dict[str, go.Figure]:
    figs = {}
    cols = NUMERIC_ALL + ["exam_score"]
    lab = [LABELS[c] for c in cols]
    corr = s["pearson"].loc[cols, cols].round(2)
    figs["heatmap"] = go.Figure(go.Heatmap(
        z=corr.values, x=lab, y=lab, zmin=-1, zmax=1, text=corr.values, texttemplate="%{text:.2f}",
        colorscale=[[0, INK], [0.5, "#FFFFFF"], [1, AMBER]], hovertemplate="%{y} × %{x}: %{z:.2f}<extra></extra>"),
        layout=dict(title="Correlação (Pearson) entre hábitos e nota", height=620, yaxis=dict(autorange="reversed")))

    ols = s["ols_table"][::-1]
    figs["drivers"] = go.Figure(go.Bar(
        x=[r["beta"] for r in ols], y=[r["label"] for r in ols], orientation="h",
        marker_color=[AMBER if r["beta"] > 0 else INK for r in ols],
        error_x=dict(type="data", symmetric=False, array=[r["hi"] - r["beta"] for r in ols],
                     arrayminus=[r["beta"] - r["lo"] for r in ols], color=SOFT),
        hovertemplate="%{y}: %{x:+.2f} pts por +1 desvio-padrão<extra></extra>"),
        layout=dict(title="Efeito de cada variável na nota (+1 desvio-padrão, IC 95%)", height=480,
                    xaxis_title="pontos na nota (regressão múltipla, variáveis padronizadas)"))

    # horas de estudo, a variável mais forte
    x = d["study_hours_per_day"]
    b1, b0 = np.polyfit(x, d["exam_score"], 1)
    xs = np.linspace(x.min(), x.max(), 50)
    figs["study_scatter"] = go.Figure([
        go.Scatter(x=x, y=d["exam_score"], mode="markers", name="aluno",
                   marker=dict(color=d["mental_health_rating"], colorscale=[[0, INK], [1, AMBER]], size=7, opacity=.7,
                               colorbar=dict(title="Saúde<br>mental")),
                   hovertemplate="%{x}h de estudo → nota %{y}<extra></extra>"),
        go.Scatter(x=xs, y=np.clip(b0 + b1 * xs, 0, 100), mode="lines", name=f"tendência: +{b1:.1f} pts/h",
                   line=dict(color=BROWN, width=3))],
        layout=dict(title="Horas de estudo × nota (cor = saúde mental)", height=460, xaxis_title="horas de estudo por dia",
                    yaxis_title="nota", legend=dict(orientation="h", y=-0.2)))
    band = d.groupby("faixa_estudo", observed=True).agg(media=("exam_score", "mean"), risco=("em_risco", "mean"), n=("exam_score", "size")).reset_index()
    figs["study_bands"] = go.Figure([
        go.Bar(x=band["faixa_estudo"].astype(str), y=band["media"].round(1), name="nota média", marker_color=AMBER,
               text=band["media"].round(1), textposition="outside", customdata=band["n"],
               hovertemplate="%{x}: nota média %{y} (n=%{customdata})<extra></extra>"),
        go.Scatter(x=band["faixa_estudo"].astype(str), y=(band["risco"] * 100).round(0), name="% em risco (<60)",
                   yaxis="y2", mode="lines+markers+text", text=(band["risco"] * 100).round(0).astype(int).astype(str) + "%",
                   textposition="top center", line=dict(color=INK, width=3))],
        layout=dict(title="Por faixa de estudo: nota média e % de alunos em risco", height=440,
                    yaxis=dict(title="nota média", range=[0, 110]),
                    yaxis2=dict(title="% em risco", overlaying="y", side="right", range=[0, 110], showgrid=False, automargin=True),
                    legend=dict(orientation="h", y=-0.2)))

    def box(col, title):
        cats = d[col].cat.categories if hasattr(d[col], "cat") else sorted(d[col].unique())
        return go.Figure([go.Box(y=d.loc[d[col] == c, "exam_score"], name=PT.get(str(c), str(c)), boxmean=True,
                                 marker_color=AMBER, line_color=INK, fillcolor=TONAL) for c in cats],
                         layout=dict(title=title, height=420, yaxis_title="nota", showlegend=False))
    figs["box_redes"] = box("faixa_redes", "Nota por faixa de uso de redes sociais")
    figs["box_sono"] = box("faixa_sono", "Nota por faixa de sono")
    figs["box_saude"] = box("faixa_saude_mental", "Nota por faixa de saúde mental")
    figs["box_tela"] = box("faixa_tela", "Nota por tempo total de tela (redes + streaming)")
    figs["box_genero"] = box("gender", "Nota por gênero")
    figs["box_trabalho"] = box("part_time_job", "Nota: trabalha meio período?")
    figs["box_pais"] = go.Figure([go.Box(y=d.loc[d["parental_education_level"] == c, "exam_score"], name=PT[c], boxmean=True,
                                         marker_color=AMBER, line_color=INK, fillcolor=TONAL)
                                  for c in ["None", "High School", "Bachelor", "Master"]],
                                 layout=dict(title="Nota por escolaridade dos pais", height=420, yaxis_title="nota", showlegend=False))

    figs["hist_score"] = go.Figure(go.Histogram(x=d["exam_score"], nbinsx=40, marker_color=AMBER, marker_line=dict(color="white", width=1)),
                                   layout=dict(title="Distribuição das notas (48 alunos tiraram 100)", height=380,
                                               xaxis_title="nota", yaxis_title="alunos", shapes=[dict(
                                                   type="line", x0=RISK_CUTOFF, x1=RISK_CUTOFF, y0=0, y1=1, yref="paper",
                                                   line=dict(color=INK, dash="dash"))],
                                               annotations=[dict(x=RISK_CUTOFF, y=1, yref="paper", text="corte de risco (60)",
                                                                 showarrow=False, xanchor="right", yanchor="top")]))

    from plotly.subplots import make_subplots
    num = HABITS[:-1] + ["age"]
    sp = make_subplots(rows=2, cols=4, subplot_titles=[LABELS[c] for c in num])
    for i, c in enumerate(num):
        sp.add_trace(go.Histogram(x=d[c], marker_color=AMBER, showlegend=False, nbinsx=25), row=i // 4 + 1, col=i % 4 + 1)
    sp.update_layout(title="Distribuição das variáveis numéricas", height=480, bargap=0.05)
    figs["dists"] = sp

    return figs


# --- exportação

def lin_params(lin: LinearRegression) -> dict:
    return {"intercept": float(lin.intercept_), "coef": dict(zip(HABITS, map(float, lin.coef_)))}


def predict_score(p: dict, x: dict) -> float:
    """Mesma conta que o app.js faz em predictScore."""
    return float(np.clip(p["intercept"] + sum(p["coef"][k] * x[k] for k in HABITS), 0, 100))


def export() -> dict:
    raw = load()
    q = quality_report(raw)
    d = add_features(raw)
    s = stats(d)
    m = fit_models(d)

    lp = lin_params(m["lin"])
    sample = d.sample(25, random_state=SEED)
    testvectors = [{"x": {h: float(r[h]) for h in HABITS},
                    "score": float(np.clip(m["lin"].predict(sample[HABITS].iloc[[i]])[0], 0, 100))}
                   for i, (_, r) in enumerate(sample.iterrows())]
    model = {
        "features": HABITS, "labels": {h: LABELS[h] for h in HABITS},
        "linreg": lp,
        "bounds": {h: [float(d[h].min()), float(d[h].max())] for h in HABITS},
        "defaults": {h: float(round(d[h].median(), 1)) for h in HABITS},
        "metrics": m["metrics"], "risk_cutoff": RISK_CUTOFF, "testvectors": testvectors,
    }
    insights = {"quality": q, "corr_table": s["corr_table"], "ols_table": s["ols_table"], "ols_r2": s["ols_r2"],
                "groups": s["groups"], "study_slope": s["study_slope"], "metrics": m["metrics"],
                "rf_importance": m["rf_importance"],
                "risk_rate": round(float(d["em_risco"].mean()), 3), "score_mean": round(float(d["exam_score"].mean()), 1)}

    OUT.mkdir(parents=True, exist_ok=True)
    dump = lambda name, obj: (OUT / name).write_text(json.dumps(obj, ensure_ascii=False, default=float), encoding="utf-8")
    dump("model.json", model)
    dump("insights.json", insights)
    figs = figures(d, s)
    dump("charts.json", {k: json.loads(f.to_json()) for k, f in figs.items()})
    return {"figs": figs, "raw": raw, "d": d, "q": q, "s": s, "m": m, "model": model, "insights": insights}


if __name__ == "__main__":
    r = export()
    d, model = r["d"], r["model"]
    # checagens rápidas: quebram se algo mudar na base ou no modelo
    assert len(d) == 1000 and r["q"]["missing_real"] == 0, "base deveria ter 1000 linhas e 0 ausentes reais"
    assert r["q"]["none_parental"] == 91 and r["q"]["missing_naive_parental"] == 91, "armadilha do 'None' mudou"
    for tv in model["testvectors"]:
        assert abs(predict_score(model["linreg"], tv["x"]) - tv["score"]) < 1e-6, "fórmula manual != sklearn"
    print(json.dumps({"metrics": model["metrics"],
                      "ols_top": [(o["label"], o["beta"], round(o["p"], 4)) for o in r["s"]["ols_table"][:8]],
                      "rf_imp": r["insights"]["rf_importance"]}, ensure_ascii=False, indent=1))
    print("ok")
