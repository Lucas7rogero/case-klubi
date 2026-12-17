// Conta da previsão e interface do site.
// Os coeficientes vêm de data/model.json, que o src/pipeline.py gera.

const K = {
  M: null,

  predictScore(x) {
    const p = K.M.linreg;
    let y = p.intercept;
    for (const f of K.M.features) y += p.coef[f] * x[f];
    return Math.min(100, Math.max(0, y));
  },

  // Cada sugestão é testada sozinha e fica dentro dos valores que existem na base.
  // Sono para em 8h porque a média cai acima disso, e a regressão linear não pega essa queda.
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

};

// --- interface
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
  // O Plotly precisa do container visível para medir, então cada gráfico é desenhado quando a aba abre.
  const drawn = new Set();
  const drawVisible = () => document.querySelectorAll('.tab:not([hidden]) [data-chart]').forEach(el => {
    if (drawn.has(el)) return;
    const f = charts[el.dataset.chart];
    if (!f) return;
    Plotly.newPlot(el, f.data, { ...f.layout, autosize: true, height: f.layout.height }, PLOT_CFG);
    drawn.add(el);
  });

  // Abas pelo hash da URL, assim dá para mandar o link direto do simulador.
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
  function render() {
    const r = K.recommend(x);
    $('#sim-score').textContent = fmt(r.base, 0);
    $('#sim-bar').style.width = r.base + '%';
    const low = r.base < K.M.risk_cutoff;
    $('#sim-risk').textContent = low ? `Abaixo de ${K.M.risk_cutoff}, faixa de risco` : `Acima de ${K.M.risk_cutoff}`;
    $('#sim-risk').className = 'pill ' + (low ? 'pill-bad' : 'pill-ok');
    $('#sim-recs').innerHTML = r.items.length
      ? r.items.map(i => `<li><span>${i.txt}</span><b>+${fmt(i.gain)} pts</b></li>`).join('')
      : '<li><span>Nenhuma mudança pequena aumenta a nota a partir daqui.</span></li>';
    $('#sim-plan').textContent = r.items.length
      ? `Com as ${r.items.length} mudanças juntas, a nota prevista vai de ${fmt(r.base, 0)} para ${fmt(r.planScore, 0)}.` : '';
  }
  render();
}

if (document.getElementById('app')) init();
