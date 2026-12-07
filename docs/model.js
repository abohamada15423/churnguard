// ChurnGuard in-browser model + a small fetch() shim so the same UI works without a server.
// Mirrors app/features.py and app/main.py.
const ChurnModel = (() => {
  let M = null;
  const load = async () => { if (!M) M = await (await fetch('model.json')).json(); return M; };

  function tenureGroup(t) {
    if (t <= 6) return '0-6 months';
    if (t <= 12) return '7-12 months';
    if (t <= 24) return '1-2 years';
    if (t <= 48) return '2-4 years';
    return '4+ years';
  }

  function addFeatures(c) {
    const r = { ...c };
    r.SeniorCitizen = String(r.SeniorCitizen);
    r.tenure = +r.tenure; r.MonthlyCharges = +r.MonthlyCharges;
    r.TotalCharges = (r.TotalCharges === '' || r.TotalCharges == null || isNaN(+r.TotalCharges)) ? 0 : +r.TotalCharges;
    r.NumServices = M.services.filter(s => r[s] === 'Yes').length;
    r.AvgMonthlySpend = r.TotalCharges / Math.max(r.tenure, 1);
    r.TenureGroup = tenureGroup(r.tenure);
    return r;
  }

  function interp(x, xs, ys) {
    if (x <= xs[0]) return ys[0];
    if (x >= xs[xs.length - 1]) return ys[ys.length - 1];
    let lo = 0, hi = xs.length - 1;
    while (hi - lo > 1) { const mid = (lo + hi) >> 1; if (xs[mid] <= x) lo = mid; else hi = mid; }
    if (xs[hi] === xs[lo]) return ys[hi];
    return ys[lo] + (ys[hi] - ys[lo]) * (x - xs[lo]) / (xs[hi] - xs[lo]);
  }

  function rawProba(c) {
    const r = addFeatures(c);
    let sum = 0;
    for (const m of M.members) {
      let z = m.intercept, k = 0;
      M.numeric.forEach((f, i) => { z += m.coef[k++] * ((r[f] - m.mean[i]) / m.scale[i]); });
      M.categorical.forEach((f, i) => {
        const cats = m.categories[i];
        for (let j = 0; j < cats.length; j++) { if (String(r[f]) === cats[j]) z += m.coef[k + j]; }
        k += cats.length;
      });
      sum += interp(z, m.iso_x, m.iso_y);
    }
    return sum / M.members.length;
  }
  const proba = c => Math.min(0.99, Math.max(0.01, rawProba(c)));

  const riskLevel = p => p >= M.threshold ? 'High' : (p >= M.threshold * 0.6 ? 'Medium' : 'Low');

  function drivers(c) {
    const out = [];
    if (c.Contract === 'Month-to-month') out.push('Month-to-month contract (≈43% churn vs ≈3% on two-year)');
    if (+c.tenure <= 12) out.push('New customer: first-year churn is ≈47% vs ≈17% after year one');
    if (c.InternetService === 'Fiber optic') out.push('Fiber optic customers churn ≈42% vs ≈19% on DSL');
    if (c.PaymentMethod === 'Electronic check') out.push('Electronic check payers churn ≈45% (highest payment method)');
    if (c.TechSupport === 'No') out.push('No tech support (≈42% churn vs ≈15% with it)');
    if (c.OnlineSecurity === 'No') out.push('No online security (≈42% churn vs ≈15% with it)');
    if (+c.MonthlyCharges >= 80) out.push('High monthly bill ≥ $80 (≈34% churn vs ≈22%)');
    return out;
  }

  function whatIf(c, base) {
    const acts = [];
    if (c.Contract === 'Month-to-month') acts.push(['Offer a discounted 1-year contract', { Contract: 'One year' }]);
    if (c.PaymentMethod === 'Electronic check' || c.PaymentMethod === 'Mailed check')
      acts.push(['Move to automatic credit-card payment', { PaymentMethod: 'Credit card (automatic)' }]);
    if (c.InternetService !== 'No') {
      if (c.TechSupport === 'No') acts.push(['Add free Tech Support for 3 months', { TechSupport: 'Yes' }]);
      if (c.OnlineSecurity === 'No') acts.push(['Bundle Online Security', { OnlineSecurity: 'Yes' }]);
    }
    return acts.map(([a, ch]) => {
      const p = proba({ ...c, ...ch });
      return { action: a, new_probability: +p.toFixed(4), reduction: +(base - p).toFixed(4) };
    }).sort((a, b) => b.reduction - a.reduction);
  }

  const REQUIRED = ['gender','SeniorCitizen','Partner','Dependents','tenure','PhoneService','MultipleLines',
    'InternetService','OnlineSecurity','OnlineBackup','DeviceProtection','TechSupport','StreamingTV',
    'StreamingMovies','Contract','PaperlessBilling','PaymentMethod','MonthlyCharges'];
  const ALLOWED = {
    gender: ['Male','Female'], SeniorCitizen: ['0','1'], Partner: ['Yes','No'], Dependents: ['Yes','No'],
    PhoneService: ['Yes','No'], MultipleLines: ['Yes','No','No phone service'],
    InternetService: ['DSL','Fiber optic','No'], Contract: ['Month-to-month','One year','Two year'],
    PaperlessBilling: ['Yes','No'],
    PaymentMethod: ['Electronic check','Mailed check','Bank transfer (automatic)','Credit card (automatic)'],
  };

  function validate(c) {
    const errs = [];
    if (!(c.tenure >= 0 && c.tenure <= 100)) errs.push('tenure must be between 0 and 100');
    if (!(c.MonthlyCharges >= 0 && c.MonthlyCharges <= 500)) errs.push('MonthlyCharges must be between 0 and 500');
    for (const [k, vals] of Object.entries(ALLOWED)) if (!vals.includes(String(c[k]))) errs.push(`${k}: invalid value "${c[k]}"`);
    return errs;
  }

  function predictOne(c) {
    if (c.TotalCharges == null || c.TotalCharges === '') c.TotalCharges = c.tenure * c.MonthlyCharges;
    const p = proba(c);
    return {
      churn_probability: +p.toFixed(4), will_churn: p >= M.threshold, risk_level: riskLevel(p),
      threshold: +M.threshold.toFixed(3), revenue_at_risk_12m: +(p * c.MonthlyCharges * 12).toFixed(2),
      drivers: drivers(c), recommendations: whatIf(c, p),
    };
  }

  function parseCsv(text) {
    const lines = text.replace(/\r/g, '').split('\n').filter(l => l.trim());
    const split = l => { const out = []; let cur = '', q = false;
      for (const ch of l) { if (ch === '"') q = !q; else if (ch === ',' && !q) { out.push(cur); cur = ''; } else cur += ch; }
      out.push(cur); return out.map(s => s.trim()); };
    const head = split(lines[0]);
    return lines.slice(1).map(l => { const v = split(l); const o = {}; head.forEach((h, i) => o[h] = v[i]); return o; });
  }

  function predictBatch(text) {
    const rows = parseCsv(text);
    if (!rows.length) throw new Error('The file has no rows.');
    const missing = REQUIRED.filter(c => !(c in rows[0]));
    if (missing.length) throw new Error('Missing columns: ' + missing.join(', '));
    if (rows.length > 20000) throw new Error('Max 20,000 rows per upload.');
    const out = rows.map((r, i) => {
      r.tenure = +r.tenure; r.MonthlyCharges = +r.MonthlyCharges;
      if (!('TotalCharges' in r)) r.TotalCharges = r.tenure * r.MonthlyCharges;
      const p = proba(r);
      return { customerID: r.customerID || String(i + 1), churn_probability: +p.toFixed(4), risk_level: riskLevel(p),
        MonthlyCharges: r.MonthlyCharges, Contract: r.Contract, tenure: r.tenure,
        revenue_at_risk_12m: +(p * r.MonthlyCharges * 12).toFixed(2), _p: p };
    }).sort((a, b) => b.churn_probability - a.churn_probability);
    const summary = {
      customers: out.length, high_risk: out.filter(r => r.risk_level === 'High').length,
      medium_risk: out.filter(r => r.risk_level === 'Medium').length,
      expected_churners: +out.reduce((s, r) => s + r._p, 0).toFixed(1),
      revenue_at_risk_12m: +out.reduce((s, r) => s + r.revenue_at_risk_12m, 0).toFixed(2),
    };
    out.forEach(r => delete r._p);
    return { summary, customers: out };
  }

  return { load, predictOne, predictBatch, validate, proba, get model() { return M; } };
})();

// fetch() shim: the UI calls /api/* exactly as it does against the FastAPI server.
(() => {
  const realFetch = window.fetch.bind(window);
  const json = (obj, status = 200) => new Response(JSON.stringify(obj), { status, headers: { 'Content-Type': 'application/json' } });
  window.fetch = async (url, opts = {}) => {
    const u = typeof url === 'string' ? url : url.url;
    if (!u.startsWith('/api/')) return realFetch(url, opts);
    const M = await ChurnModel.load();
    try {
      if (u === '/api/health') return json({ status: 'ok', model: 'Logistic Regression (in-browser)', threshold: +M.threshold.toFixed(3) });
      if (u === '/api/metrics') return json(M.metrics);
      if (u === '/api/predict') {
        const c = JSON.parse(opts.body);
        const errs = ChurnModel.validate(c);
        if (errs.length) return json({ detail: errs.map(msg => ({ msg })) }, 422);
        return json(ChurnModel.predictOne(c));
      }
      if (u === '/api/predict/batch') {
        const file = opts.body.get('file');
        return json(ChurnModel.predictBatch(await file.text()));
      }
      return json({ detail: 'Not found' }, 404);
    } catch (e) { return json({ detail: e.message }, 400); }
  };
})();
