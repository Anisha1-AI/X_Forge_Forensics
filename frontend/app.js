/* X-Forge Forensics – app.js */
'use strict';

const API = '';   // same origin
let currentJobId = null;
let pollTimer    = null;
let resultData   = null;
let selectedFile = null;

const ICONS = {
  FAKE: '<svg viewBox="0 0 44 44" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"><path d="M22 5 41 38H3z"/><path d="M22 17v10M22 32v.5"/></svg>',
  REAL: '<svg viewBox="0 0 44 44" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"><circle cx="22" cy="22" r="17"/><path d="m14 22.5 6 6 11-13"/></svg>',
  UNCERTAIN: '<svg viewBox="0 0 44 44" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"><circle cx="22" cy="22" r="17"/><path d="M17 17a5 5 0 1 1 7 4.6c-1.4.8-2 1.6-2 3.4M22 31v.5"/></svg>',
  OK: '<svg viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="10" cy="10" r="8"/><path d="m6.5 10.5 2.5 2.5 4.5-5.5"/></svg>'
};

// ── DOM refs ──────────────────────────────────────────────────────────────────
const $  = id => document.getElementById(id);
const dropzone    = $('dropzone');
const fileInput   = $('file-input');
const filePreview = $('file-preview');
const analyzeBtn  = $('analyze-btn');
const btnText     = $('btn-text');
const progressWrap= $('progress-wrap');
const progressBar = $('progress-bar');
const progressPct = $('progress-pct');
const progressStage=$('progress-stage');
const resultsSection=$('results-section');
const toastEl     = $('toast');

// ── Health check ──────────────────────────────────────────────────────────────
async function checkHealth() {
  try {
    const r = await fetch(`${API}/health`);
    if (!r.ok) throw new Error();
    const d = await r.json();
    $('status-dot').className = 'dot pulse';
    $('status-text').textContent = d.models?.bilstm_active
      ? 'BiLSTM Active · ' + (d.models?.device || 'cuda')
      : 'System Ready';
  } catch {
    $('status-dot').className = 'dot red';
    $('status-text').textContent = 'Server offline';
  }
}
checkHealth();

// ── Drag and drop ─────────────────────────────────────────────────────────────
dropzone.addEventListener('dragover',  e => { e.preventDefault(); dropzone.classList.add('drag'); });
dropzone.addEventListener('dragleave', ()  => dropzone.classList.remove('drag'));
dropzone.addEventListener('drop', e => {
  e.preventDefault(); dropzone.classList.remove('drag');
  const f = e.dataTransfer.files[0];
  if (f) setFile(f);
});
fileInput.addEventListener('change', () => { if (fileInput.files[0]) setFile(fileInput.files[0]); });
$('file-remove').addEventListener('click', clearFile);

function setFile(f) {
  selectedFile = f;
  $('fname').textContent = f.name;
  $('fsize').textContent = formatBytes(f.size);
  filePreview.classList.add('show');
  analyzeBtn.disabled = false;
  btnText.textContent = `Analyze "${shortenName(f.name)}"`;
}

function clearFile() {
  selectedFile = null;
  fileInput.value = '';
  filePreview.classList.remove('show');
  analyzeBtn.disabled = true;
  btnText.textContent = 'Select a video to begin';
}

// ── Analyze ───────────────────────────────────────────────────────────────────
analyzeBtn.addEventListener('click', async () => {
  if (!selectedFile) return;
  startAnalysis();
});

async function startAnalysis() {
  const file = selectedFile;
  clearInterval(pollTimer);
  _prog = 20; _phase = 0;
  document.querySelectorAll('.step-pill').forEach(p => p.className = 'step-pill');
  setStep('upload', 'active');
  setProgress(5, 'Uploading video…');
  analyzeBtn.disabled = true;
  btnText.innerHTML = '<span class="spinner"></span> Uploading…';
  progressWrap.classList.add('show');
  resultsSection.classList.remove('show');

  // Upload
  const form = new FormData();
  form.append('file', file);
  let jobId;
  try {
    const r = await fetch(`${API}/upload`, { method: 'POST', body: form });
    if (!r.ok) throw new Error(await r.text());
    const d = await r.json();
    jobId = d.job_id;
    currentJobId = jobId;
    setStep('upload', 'done');
    setProgress(15, 'Job queued — starting analysis…');
    btnText.innerHTML = '<span class="spinner"></span> Analyzing…';
  } catch (err) {
    toast('Upload failed: ' + err.message, 'error');
    resetBtn();
    return;
  }

  // Poll
  pollTimer = setInterval(() => pollJob(jobId), 1800);
}

async function pollJob(jobId) {
  try {
    const r = await fetch(`${API}/status/${jobId}`);
    if (!r.ok) return;
    const s = await r.json();

    if (s.status === 'queued') {
      setProgress(20, 'Queued — waiting for GPU…');
    } else if (s.status === 'running') {
      advanceProgress();
    } else if (s.status === 'done') {
      clearInterval(pollTimer);
      setStep('done', 'done');
      setProgress(100, 'Complete!');
      await loadResult(jobId);
    } else if (s.status === 'failed') {
      clearInterval(pollTimer);
      toast('Analysis failed: ' + (s.message || 'Unknown error'), 'error');
      resetBtn();
    }
  } catch { /* ignore transient */ }
}

let _prog = 20;
let _phase = 0;
const PHASES = [
  [25, 50, 'face',  'Running face stream…'],
  [50, 70, 'mouth', 'Analyzing mouth region…'],
  [70, 90, 'av',    'Audio-visual sync check…'],
];

function advanceProgress() {
  if (_phase < PHASES.length) {
    const [lo, hi, step, label] = PHASES[_phase];
    if (_prog < hi) {
      _prog = Math.min(_prog + 2, hi);
      setStep(step, 'active');
      setProgress(_prog, label);
    } else {
      setStep(step, 'done');
      _phase++;
    }
  }
}

async function loadResult(jobId) {
  const r = await fetch(`${API}/result/${jobId}`);
  resultData = await r.json();
  renderResult(resultData, jobId);
  resetBtn();
}

// ── Render ────────────────────────────────────────────────────────────────────
function renderResult(d, jobId) {
  resultsSection.classList.add('show');
  resultsSection.scrollIntoView({ behavior: 'smooth', block: 'start' });

  // Verdict banner
  const verdict = (d.verdict || 'UNCERTAIN').toUpperCase();
  const fused   = d.fused_score ?? d.confidence ?? null;
  const banner  = $('verdict-banner');
  banner.className = 'verdict-banner fade-up ' +
    (verdict === 'FAKE' ? 'fake' : verdict === 'REAL' ? 'real' : 'uncertain');
  $('verdict-icon').innerHTML = ICONS[verdict] || ICONS.UNCERTAIN;
  $('verdict-label').textContent = verdict === 'FAKE' ? 'Likely Deepfake'
                                 : verdict === 'REAL' ? 'Appears Authentic' : 'Inconclusive';
  $('verdict-desc').textContent  = verdict === 'FAKE'
    ? 'The multimodal analysis found significant indicators of manipulation.'
    : verdict === 'REAL'
    ? 'No significant signs of deepfake manipulation were detected.'
    : 'Results are ambiguous — manual review is recommended.';
  $('confidence-val').textContent = fused != null ? pct(fused) : 'N/A';
  const gm = $('gauge-marker');
  if (gm) {
    gm.style.visibility = fused != null ? 'visible' : 'hidden';
    gm.style.left = '0%';
    requestAnimationFrame(() => requestAnimationFrame(() => {
      gm.style.left = (Math.min(Math.max(fused ?? 0, 0), 1) * 100) + '%';
    }));
  }

  // Full-face stream
  const ff = d.fullface || {};
  fillStream('ff', ff);

  // Mouth stream
  const mo = d.mouth || {};
  fillStream('mo', mo);

  // AV branch
  const av = d.av || {};
  if (!av.available) {
    $('av-unavail').style.display = 'block';
    $('av-scores').style.display  = 'none';
  } else {
    $('av-ned').textContent = av.ned  != null ? av.ned.toFixed(4)  : 'N/A';
    $('av-ned').style.color = av.ned  != null && av.ned  > 0.6 ? 'var(--red)' : 'var(--green)';
    $('av-wer').textContent = av.wer  != null ? av.wer.toFixed(4)  : 'N/A';
    $('av-cer').textContent = av.cer  != null ? av.cer.toFixed(4)  : 'N/A';
    if (av.lip_text || av.audio_text) {
      $('av-transcript-box').style.display = 'block';
      $('av-lip').textContent   = av.lip_text   || '—';
      $('av-audio').textContent = av.audio_text || '—';
    }
  }

  // Segments
  const segs = d.flagged_segments || [];
  const sc = $('segs-container');
  if (segs.length === 0) {
    sc.innerHTML = '<div class="no-segments">' + ICONS.OK + 'No suspicious intervals detected</div>';
  } else {
    sc.innerHTML = segs.map(s => `
      <div class="segment-item">
        <div class="segment-time">${s.start_s.toFixed(2)}s – ${s.end_s.toFixed(2)}s</div>
        <div class="segment-info">
          <div class="segment-title">Suspicious interval · ${(s.end_s - s.start_s).toFixed(2)}s duration</div>
          <div class="segment-meta">mean ${pct(s.mean_prob)} · peak ${pct(s.peak_prob)} at ${s.peak_time_s.toFixed(2)}s</div>
        </div>
      </div>`).join('');
  }

  // Heatmaps
  loadHeatmaps(jobId);

  // Trigger non-blocking grounded AI report generation
  loadAIReport(jobId);

  // Chain of custody
  const c = d.chain_of_custody || {};
  const rows = [
    ['File SHA-256',      c.sha256 ? c.sha256.substring(0,16) + '…' : '—'],
    ['Received',          c.received_at ? new Date(c.received_at).toLocaleString() : '—'],
    ['Inference start',   c.inference_start ? new Date(c.inference_start).toLocaleString() : '—'],
    ['Inference end',     c.inference_end   ? new Date(c.inference_end).toLocaleString()   : '—'],
    ['Full-face ckpt',    c.fullface_ckpt_sha256 ? c.fullface_ckpt_sha256.substring(0,20)+'…' : '—'],
    ['Mouth ckpt',        c.mouth_ckpt_sha256    ? c.mouth_ckpt_sha256.substring(0,20)+'…'    : '—'],
    ['API version',       c.api_version || '—'],
    ['BiLSTM active',     d.bilstm_active ? '✓ Yes' : '✗ No'],
  ];
  $('custody-rows').innerHTML = rows.map(([k,v]) => `
    <div class="custody-row">
      <span class="custody-key">${k}</span>
      <span class="custody-val">${v}</span>
    </div>`).join('');

  // Actions
  $('dl-pdf-btn').onclick  = () => window.open(`/report/${jobId}?format=pdf`);
  $('dl-html-btn').onclick = () => window.open(`/report/${jobId}?format=html`);
  const copyRepBtn = $('btn-copy-report');
  if (copyRepBtn) {
    copyRepBtn.onclick = () => {
      if (!currentReportData) { toast('Report is still generating…'); return; }
      navigator.clipboard.writeText(JSON.stringify(currentReportData, null, 2));
      toast('Full Report JSON copied');
    };
  }
  $('copy-json-btn').onclick = () => {
    navigator.clipboard.writeText(JSON.stringify(resultData, null, 2));
    toast('JSON copied to clipboard');
  };
  $('new-btn').onclick = () => {
    clearFile();
    resultsSection.classList.remove('show');
    progressWrap.classList.remove('show');
    _prog = 20; _phase = 0;
    document.querySelectorAll('.step-pill').forEach(p => p.className = 'step-pill');
    window.scrollTo({ top: 0, behavior: 'smooth' });
  };
}

let currentReportData = null;

async function loadAIReport(jobId) {
  const ragDot = $('tier-rag-dot');
  const ragText = $('tier-rag-text');
  const llmDot = $('tier-llm-dot');
  const llmText = $('tier-llm-text');
  const contentBody = $('report-content-body');
  const sourcesSec = $('report-sources-section');
  const sourcesList = $('report-sources-list');
  const subEl = $('report-viewer-sub');

  if (ragDot) ragDot.className = 'tier-dot yellow';
  if (ragText) ragText.textContent = 'Retrieving…';
  if (llmDot) llmDot.className = 'tier-dot yellow';
  if (llmText) llmText.textContent = 'Generating…';
  if (contentBody) {
    contentBody.innerHTML = '<div class="report-loading" style="color:var(--muted);font-size:13px;display:flex;align-items:center;gap:8px"><span class="spinner"></span> Generating AI-assisted forensic report from analysis and knowledge base…</div>';
  }
  if (sourcesSec) sourcesSec.style.display = 'none';

  try {
    const res = await fetch(`${API}/api/report/generate`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ job_id: jobId }),
    });

    if (!res.ok) throw new Error('Report generation API returned ' + res.status);
    const rep = await res.json();
    currentReportData = rep;

    // Update Status Badges
    const gen = rep.generation || {};
    if (gen.rag_status === 'retrieved') {
      if (ragDot) ragDot.className = 'tier-dot green';
      if (ragText) ragText.textContent = `Retrieved (${rep.sources?.length || 0} chunks)`;
    } else {
      if (ragDot) ragDot.className = 'tier-dot yellow';
      if (ragText) ragText.textContent = 'No relevant chunks';
    }

    if (gen.llm_status === 'generated') {
      if (llmDot) llmDot.className = 'tier-dot green';
      if (llmText) llmText.textContent = `Generated (${gen.llm_model || 'Llama'})`;
      if (subEl) subEl.textContent = `Grounded synthesis by ${gen.llm_model || 'Llama'} • Grounded in retrieved forensic standards (${gen.level})`;
    } else {
      if (llmDot) llmDot.className = 'tier-dot yellow';
      if (llmText) llmText.textContent = 'Unavailable (Degraded Mode)';
      if (subEl) subEl.textContent = 'Deterministic forensic summary • AI generation service offline';
    }

    // Render Sections
    const sections = [
      ['1. Executive Summary', rep.summary],
      ['2. Evidence Information', `Case: ${rep.case_information?.case_id || 'N/A'} | Hash: ${rep.case_information?.file_hash?.substring(0,24) || 'N/A'}… | Ingested: ${rep.case_information?.ingested_at || 'N/A'}`],
      ['3. Methodology', rep.methodology],
      ['4. Model Findings', rep.model_findings],
      ['5. Forensic Indicators', rep.forensic_indicators],
      ['6. Visual Evidence', rep.visual_evidence],
      ['7. Grounded Interpretation', rep.rag_interpretation],
      ['8. Limitations & Judicial Caveats', rep.limitations],
      ['9. Conclusion', rep.conclusion],
    ];

    if (contentBody) {
      contentBody.innerHTML = sections.map(([title, body]) => {
        if (!body) return '';
        return `
          <div class="report-section">
            <h3>${title}</h3>
            <p>${escapeHtml(body).replace(/\\n\\n/g, '</p><p>').replace(/\\n/g, '<br/>')}</p>
          </div>`;
      }).join('');
    }

    // Render Sources
    const srcs = rep.sources || [];
    if (srcs.length > 0 && sourcesSec && sourcesList) {
      sourcesSec.style.display = 'block';
      sourcesList.innerHTML = srcs.map((s, idx) => `
        <div class="source-card-ui">
          <div class="src-title">[${idx + 1}] ${escapeHtml(s.title || 'Standard')}</div>
          <div class="src-meta">Source: ${escapeHtml(s.source || '')} · ID: ${escapeHtml(s.document_id || '')} · Relevance: ${(s.score || 0).toFixed(4)}</div>
          <div class="src-content">${escapeHtml(s.content || '').substring(0, 320)}…</div>
        </div>`).join('');
    }

  } catch (err) {
    console.warn('[report] Report generation failed:', err);
    if (ragDot) ragDot.className = 'tier-dot yellow';
    if (ragText) ragText.textContent = 'Unavailable';
    if (llmDot) llmDot.className = 'tier-dot yellow';
    if (llmText) llmText.textContent = 'Temporarily unavailable';
    if (contentBody) {
      contentBody.innerHTML = `
        <div style="padding: 12px 14px; background: var(--sunk); border-left: 3px solid #eab308; border-radius: 4px; font-size: 13px; color: var(--muted);">
          <b>Notice:</b> The automated forensic analysis completed successfully. The knowledge-based report generation service is currently offline.<br/>
          All raw detection scores and Grad-CAM heatmaps above remain fully verified.
        </div>`;
    }
  }
}

function escapeHtml(str) {
  if (!str) return '';
  return String(str)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#039;');
}

function fillStream(prefix, data) {
  const scores = [
    ['mean',   data.mean_prob],
    ['median', data.median_prob],
    ['top30',  data.top30_prob],
    ['max',    data.max_prob],
  ];
  scores.forEach(([key, val]) => {
    const v = val ?? 0;
    const fill = $(prefix + '-' + key + '-bar');
    const num  = $(prefix + '-' + key + '-val');
    if (!fill || !num) return;
    fill.style.width = pct(v);
    fill.className   = 'prob-bar-fill ' + barClass(v);
    num.textContent  = pct(v);
    num.style.color  = scoreColor(v);
  });
  const sampEl = $(prefix + '-samples');
  const faceEl = $(prefix + '-faces');
  if (sampEl) sampEl.textContent = data.n_samples ?? '—';
  if (faceEl) faceEl.textContent = data.n_face    ?? '—';

  // Method badge
  const badgeEl = $(prefix + '-method-badge');
  if (badgeEl) {
    const m = data.temporal_method || 'unknown';
    if (m === 'bilstm') {
      badgeEl.innerHTML = '<span class="method-badge bilstm">BiLSTM</span>';
    } else {
      badgeEl.innerHTML = `<span class="method-badge moving-avg">${m.replace('_', ' ')}</span>`;
    }
  }
}

async function loadHeatmaps(jobId) {
  try {
    const r = await fetch(`${API}/heatmaps/${jobId}`);
    if (!r.ok) return;
    const { frames } = await r.json();
    if (!frames || frames.length === 0) return;

    const card = $('heatmap-card');
    const grid = $('heatmap-grid');
    card.style.display = 'block';
    grid.innerHTML = frames.map(f => `
      <div class="heatmap-item">
        <img src="/heatmap/${jobId}/${f}" alt="${f}" loading="lazy">
      </div>`).join('');
  } catch { /* no heatmaps */ }
}

// ── Helpers ───────────────────────────────────────────────────────────────────
function pct(v) { return v != null ? (v * 100).toFixed(1) + '%' : '—'; }

function barClass(v) {
  if (v < 0.35) return 'safe';
  if (v < 0.60) return 'warn';
  return 'danger';
}

function scoreColor(v) {
  if (v < 0.35) return 'var(--green)';
  if (v < 0.60) return 'var(--yellow)';
  return 'var(--red)';
}

function formatBytes(b) {
  if (b < 1024)       return b + ' B';
  if (b < 1048576)    return (b/1024).toFixed(1) + ' KB';
  return (b/1048576).toFixed(2) + ' MB';
}

function shortenName(n) {
  return n.length > 24 ? n.substring(0, 22) + '…' : n;
}

function setProgress(val, label) {
  progressBar.style.width = val + '%';
  progressPct.textContent = val + '%';
  if (label) progressStage.textContent = label;
}

function setStep(step, state) {
  const el = document.querySelector(`.step-pill[data-step="${step}"]`);
  if (el) el.className = 'step-pill ' + state;
}

function resetBtn() {
  analyzeBtn.disabled = false;
  btnText.textContent = 'Analyze Another';
}

let _toastTimer;
function toast(msg) {
  toastEl.textContent = msg;
  toastEl.classList.add('show');
  clearTimeout(_toastTimer);
  _toastTimer = setTimeout(() => toastEl.classList.remove('show'), 3000);
}
