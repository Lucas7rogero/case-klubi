// Lógica dos modelos (pura, testável em selftest.html) + interface.
// Os parâmetros vêm de data/model.json, gerado por src/pipeline.py.

const K = {
  M: null,

  predictScore(x) {
    const p = K.M.linreg;
    let y = p.intercept;
    for (const f of K.M.features) y += p.coef[f] * x[f];
    return Math.min(100, Math.max(0, y));
  },

  // Contribuição de cada variável (padronizada) para o log-odds de risco.
  riskParts(x) {
    const { mean, std } = K.M.scaler, c = K.M.logreg.coef;
    return Object.fromEntries(K.M.features.map(f => [f, c[f] * (x[f] - mean[f]) / std[f]]));
  },

  predictRisk(x) {
    const z = K.M.logreg.intercept + Object.values(K.riskParts(x)).reduce((a, b) => a + b, 0);
    return 1 / (1 + Math.exp(-z));
  },

  segmentOf(x) {
    const c = K.M.segments.cuts;
    if (x.study_hours_per_day < c.study) return x.mental_health_rating < c.mental ? 'prioridade' : 'potencial';
    return x.mental_health_rating < c.mental ? 'sobrecarga' : 'alta';
  },

  // Mudanças realistas, uma de cada vez, sempre dentro do intervalo observado na base.
  // Sono para em 8h: a nota média cai acima disso (ver análise), o linear não captura.
  STEPS: [
    { f: 'study_hours_per_day', d: +1, txt: 'Estudar 1h a mais por dia' },
    { f: 'social_media_hours', d: -1, txt: 'Usar 1h a menos de redes sociais' },
    { f: 'netflix_hours', d: -1, txt: 'Ver 1h a menos de streaming' },
    { f: 'sleep_hours', d: +1, cap: 8, txt: 'Dormir 1h a mais (até 8h)' },
    { f: 'exercise_frequency', d: +2, txt: 'Fazer exercício 2 dias a mais por semana' },
    { f: 'mental_health_rating', d: +2, txt: 'Cuidar da saúde mental (+2 pontos na escala)' },
    { f: 'attendance_percentage', d: +5, txt: 'Aumentar a frequência em 5 p.p.' },
  ],

  recommend(x, k = 3) {
    const base = K.predictScore(x), out = [];
    for (const s of K.STEPS) {
      let [lo, hi] = K.M.bounds[s.f];
      if (s.cap !== undefined) hi = Math.min(hi, s.cap);
      const to = Math.min(hi, Math.max(lo, x[s.f] + s.d));
      if (to === x[s.f]) continue;
      const gain = K.predictScore({ ...x, [s.f]: to }) - base;
      if (gain > 0.05) out.push({ ...s, from: x[s.f], to, gain });
    }
    out.sort((a, b) => b.gain - a.gain);
    const top = out.slice(0, k);
    const plan = { ...x };
    top.forEach(r => (plan[r.f] = r.to));
    return { base, items: top, planScore: K.predictScore(plan) };
  },

  LIMITS: {
    study_hours_per_day: [0, 24], social_media_hours: [0, 24], netflix_hours: [0, 24],
    attendance_percentage: [0, 100], sleep_hours: [0, 24], exercise_frequency: [0, 7], mental_health_rating: [1, 10],
  },

  parseCSV(text) {
    const lines = text.replace(/^﻿/, '').split(/\r?\n/).filter(l => l.trim());
    if (!lines.length) return { header: [], rows: [] };
    const sep = lines[0].includes(';') && !lines[0].includes(',') ? ';' : ',';
    const header = lines[0].split(sep).map(h => h.trim().replace(/^"|"$/g, ''));
    const rows = lines.slice(1).map(l => {
      const cells = l.split(sep).map(c => c.trim().replace(/^"|"$/g, ''));
      return Object.fromEntries(header.map((h, i) => [h, cells[i] ?? '']));
    });
    return { header, rows };
  },

  // Retorna linhas válidas (numéricas) e erros legíveis. Nunca lança exceção.
  validateRows(header, rows) {
    const missing = K.M.features.filter(f => !header.includes(f));
    if (missing.length) return { ok: [], errors: [`Faltam colunas no arquivo: ${missing.join(', ')}.`] };
    const ok = [], errors = [];
    rows.forEach((r, i) => {
      const id = r.student_id || `linha ${i + 2}`, x = { id }, bad = [];
      for (const f of K.M.features) {
        const v = Number(String(r[f]).replace(',', '.'));
        const [lo, hi] = K.LIMITS[f];
        if (r[f] === '' || !Number.isFinite(v)) bad.push(`${f} não é número ("${r[f]}")`);
        else if (v < lo || v > hi) bad.push(`${f}=${v} fora de ${lo}–${hi}`);
        x[f] = v;
      }
      const day = x.study_hours_per_day + x.social_media_hours + x.netflix_hours + x.sleep_hours;
      if (!bad.length && day > 24) bad.push(`estudo + telas + sono somam ${day.toFixed(1)}h (> 24h)`);
      bad.length ? errors.push(`${id}: ${bad.join('; ')}.`) : ok.push(x);
    });
    return { ok, errors };
  },
};

// ======================================================================= UI
const $ = (s, el = document) => el.querySelector(s);
const fmt = (n, d = 1) => n.toLocaleString('pt-BR', { minimumFractionDigits: d, maximumFractionDigits: d });
const PLOT_CFG = { displayModeBar: false, responsive: true };

async function init() {
  let charts;
  try {
    [K.M, charts] = await Promise.all(['data/model.json', 'data/charts.json'].map(u => fetch(u).then(r => r.json())));
  } catch {
    $('#load-error').hidden = false;
    return;
  }
  // Gráficos: desenha cada um só quando a aba dele aparece (Plotly mede o container visível).
  const drawn = new Set();
  const drawVisible = () => document.querySelectorAll('.tab:not([hidden]) [data-chart]').forEach(el => {
    if (drawn.has(el)) return;
    const f = charts[el.dataset.chart];
    if (!f) return;
    Plotly.newPlot(el, f.data, { ...f.layout, autosize: true, height: f.layout.height }, PLOT_CFG);
    drawn.add(el);
  });

  // Abas com hash (#simulador etc.) para dar para compartilhar o link direto.
  const show = id => {
    if (!document.getElementById(id)) id = 'analise';
    document.querySelectorAll('.tab').forEach(t => (t.hidden = t.id !== id));
    document.querySelectorAll('nav a').forEach(a => a.setAttribute('aria-current', a.hash === '#' + id ? 'page' : 'false'));
    drawVisible();
  };
  addEventListener('hashchange', () => { show(location.hash.slice(1)); scrollTo(0, 0); });
  show(location.hash.slice(1) || 'analise');

  heroDemo();
  simulator();
  segments();
  riskTab();
}

function heroDemo() {
  const s = $('#hero-study'), out = $('#hero-score'), lab = $('#hero-hours');
  const base = { ...K.M.defaults };
  const upd = () => {
    const v = Number(s.value);
    lab.textContent = fmt(v);
    out.textContent = fmt(K.predictScore({ ...base, study_hours_per_day: v }), 0);
  };
  s.addEventListener('input', upd);
  upd();
}

function simulator() {
  const form = $('#sim-form'), x = { ...K.M.defaults };
  const UNITS = { study_hours_per_day: 'h', social_media_hours: 'h', netflix_hours: 'h', attendance_percentage: '%',
    sleep_hours: 'h', exercise_frequency: ' dias', mental_health_rating: '' };
  for (const f of K.M.features) {
    const [lo, hi] = K.M.bounds[f], step = ['exercise_frequency', 'mental_health_rating'].includes(f) ? 1 : 0.1;
    const row = document.createElement('label');
    row.className = 'slider';
    row.innerHTML = `<span>${K.M.labels[f]}</span><output></output>
      <input type="range" min="${lo}" max="${hi}" step="${step}" value="${x[f]}" name="${f}">`;
    form.append(row);
    const inp = $('input', row), o = $('output', row);
    const set = () => { x[f] = Number(inp.value); o.textContent = fmt(x[f], step < 1 ? 1 : 0) + UNITS[f]; render(); };
    inp.addEventListener('input', set);
    o.textContent = fmt(x[f], step < 1 ? 1 : 0) + UNITS[f];
  }
  const SEG = Object.fromEntries(K.M.segments.profiles.map(p => [p.key, p]));
  function render() {
    const r = K.recommend(x), risk = K.predictRisk(x), seg = SEG[K.segmentOf(x)];
    $('#sim-score').textContent = fmt(r.base, 0);
    $('#sim-bar').style.width = r.base + '%';
    const high = risk >= K.M.logreg.threshold;
    $('#sim-risk').textContent = high ? `Em risco: ${fmt(risk * 100, 0)}% de chance de nota abaixo de ${K.M.risk_cutoff}` : `Fora de risco (${fmt(risk * 100, 0)}% de chance de nota abaixo de ${K.M.risk_cutoff})`;
    $('#sim-risk').className = 'pill ' + (high ? 'pill-bad' : 'pill-ok');
    $('#sim-seg').innerHTML = `Segmento: <a href="#segmentos">${seg.name}</a>`;
    $('#sim-recs').innerHTML = r.items.length
      ? r.items.map(i => `<li><span>${i.txt}</span><b>+${fmt(i.gain)} pts</b></li>`).join('')
      : '<li><span>Os hábitos já estão no melhor ponto que a base permite medir.</span></li>';
    $('#sim-plan').textContent = r.items.length
      ? `Fazendo as ${r.items.length} mudanças juntas: ${fmt(r.base, 0)} vira ${fmt(r.planScore, 0)}.` : '';
  }
  render();
}

function segments() {
  const cuts = K.M.segments.cuts;
  $('#seg-cuts').textContent = `${fmt(cuts.study)}h de estudo por dia e nota ${cuts.mental} de saúde mental`;
  $('#seg-cards').innerHTML = K.M.segments.profiles.map(p => `
    <article class="seg seg-${p.key}">
      <h3>${p.name}</h3>
      <p class="seg-desc">${p.desc}</p>
      <dl>
        <div><dt>Alunos</dt><dd>${p.n}</dd></div>
        <div><dt>Nota média</dt><dd>${fmt(p.score_mean)}</dd></div>
        <div><dt>Em risco</dt><dd>${fmt(p.risk_rate * 100, 0)}%</dd></div>
        <div><dt>Telas &gt; 5h/dia</dt><dd>${fmt(p.screen_heavy * 100, 0)}%</dd></div>
      </dl>
      <p class="seg-action"><strong>O que fazer:</strong> ${p.action}</p>
    </article>`).join('');
}

function riskTab() {
  const SEG = Object.fromEntries(K.M.segments.profiles.map(p => [p.key, p]));
  const m = K.M.metrics.risk;
  $('#risk-metrics').textContent = `No teste, o alerta encontrou ${fmt(m.recall * 100, 0)}% dos alunos que de fato ficaram abaixo de ${K.M.risk_cutoff} (recall), e ${fmt(m.precision * 100, 0)}% dos alertas estavam certos (precisão). AUC ${fmt(m.auc, 2)}.`;
  let last = [];
  const run = text => {
    const { header, rows } = K.parseCSV(text);
    const { ok, errors } = K.validateRows(header, rows);
    $('#risk-errors').hidden = !errors.length;
    $('#risk-errors').innerHTML = errors.length ? `<strong>${errors.length} linha(s) não avaliadas.</strong> Corrija e envie de novo:<ul>${errors.map(e => `<li>${e}</li>`).join('')}</ul>` : '';
    last = ok.map(x => {
      const parts = K.riskParts(x);
      const driver = Object.entries(parts).sort((a, b) => b[1] - a[1])[0][0];
      return { ...x, risk: K.predictRisk(x), score: K.predictScore(x), seg: K.segmentOf(x), driver, top: K.recommend(x, 1).items[0] };
    }).sort((a, b) => b.risk - a.risk);
    const thr = K.M.logreg.threshold, flagged = last.filter(r => r.risk >= thr).length;
    $('#risk-summary').textContent = last.length ? `${last.length} alunos avaliados, ${flagged} em risco.` : '';
    $('#risk-table tbody').innerHTML = last.map(r => `
      <tr class="${r.risk >= thr ? 'is-risk' : ''}">
        <td>${r.id}</td>
        <td><span class="meter" style="--v:${r.risk * 100}%"></span>${fmt(r.risk * 100, 0)}%</td>
        <td>${fmt(r.score, 0)}</td>
        <td>${SEG[r.seg].name}</td>
        <td>${K.M.labels[r.driver]}</td>
        <td>${r.top ? `${r.top.txt} (+${fmt(r.top.gain)})` : '—'}</td>
      </tr>`).join('');
    $('#risk-out').hidden = !last.length;
  };
  $('#risk-file').addEventListener('change', e => {
    const f = e.target.files[0];
    if (f) f.text().then(run);
  });
  $('#risk-sample').addEventListener('click', () => fetch('exemplo_novos_alunos.csv').then(r => r.text()).then(run));
  $('#risk-download').addEventListener('click', () => {
    const head = 'student_id,prob_risco,nota_prevista,segmento,principal_fator,acao_sugerida';
    const body = last.map(r => [r.id, r.risk.toFixed(3), r.score.toFixed(1), SEG[r.seg].name, K.M.labels[r.driver], r.top ? r.top.txt : '']
      .map(v => `"${String(v).replace(/"/g, '""')}"`).join(','));
    const a = Object.assign(document.createElement('a'), {
      href: URL.createObjectURL(new Blob(['﻿' + [head, ...body].join('\n')], { type: 'text/csv' })), download: 'alunos_priorizados.csv' });
    a.click();
  });
}

if (document.getElementById('app')) init();
