'use strict';

const SAMPLES = [
  {
    label: 'Prize Winner',
    subject: "You've WON $10,000!!!",
    body: "CONGRATULATIONS! You have been SELECTED as our LUCKY winner! Claim your $10,000 prize NOW before it expires! Click here immediately. This is a limited time offer!",
    type: 'spam'
  },
  {
    label: 'Team Meeting',
    subject: 'Re: Q4 Planning sync tomorrow',
    body: "Hi Sarah,\n\nJust wanted to confirm our meeting tomorrow at 3pm in the main conference room. I've attached the agenda and Q3 report for review.\n\nLet me know if you need anything else before then.\n\nBest,\nMichael",
    type: 'safe'
  },
  {
    label: 'Account Alert',
    subject: 'URGENT: Your account will be suspended',
    body: "Dear Customer, Your bank account requires IMMEDIATE verification. Your account will be permanently suspended within 24 hours unless you click the link below and verify your personal details. ACT NOW!",
    type: 'spam'
  },
  {
    label: 'Project Update',
    subject: 'Staging deployment ready for QA',
    body: "Team,\n\nI've pushed the latest bug fixes to staging. All unit tests are passing and the build looks clean. The PR notes cover the main changes. Please review when you get a chance.\n\nThanks",
    type: 'safe'
  },
  {
    label: 'Work From Home',
    subject: 'Make $5000 daily - SECRET method!',
    body: "Earn $5000 per day working from home! Doctors HATE this secret method. Guaranteed income with zero investment. Thousands already earning. Join FREE today and start making money!",
    type: 'spam'
  },
  {
    label: 'Invoice Request',
    subject: 'Invoice for October services',
    body: "Hi,\n\nPlease find attached the invoice for October's consulting services as discussed. Total amount is $2,400 due within 30 days.\n\nFeel free to reach out if you have any questions.\n\nRegards,\nAlex",
    type: 'safe'
  }
];

let currentAlgo = 'nb';
let analysisHistory = [];

// ─── Init ────────────────────────────────────────────────────────────────────
function init() {
  renderSamples();
  setupCharCount();
  updateStats();
}

function renderSamples() {
  const list = document.getElementById('sample-list');
  list.innerHTML = SAMPLES.map((s, i) => `
    <div class="sample-item" onclick="loadSample(${i})">
      <div class="sample-dot" style="background:${s.type === 'spam' ? '#dc2626' : '#16a34a'}"></div>
      <span class="sample-label">${s.label}</span>
      <span class="sample-tag ${s.type}">${s.type}</span>
    </div>
  `).join('');
}

function setupCharCount() {
  const ta = document.getElementById('email-body');
  ta.addEventListener('input', () => {
    const n = ta.value.length;
    document.getElementById('char-count').textContent = `${n} character${n !== 1 ? 's' : ''}`;
  });
}

function loadSample(i) {
  const s = SAMPLES[i];
  document.getElementById('email-subject').value = s.subject;
  document.getElementById('email-body').value = s.body;
  const n = s.body.length;
  document.getElementById('char-count').textContent = `${n} characters`;
}

function setAlgo(a) {
  currentAlgo = a;
  document.getElementById('algo-nb').classList.toggle('active', a === 'nb');
  document.getElementById('algo-svm').classList.toggle('active', a === 'svm');
  document.getElementById('active-algo-badge').textContent =
    a === 'nb' ? 'Naive Bayes Active' : 'SVM Active';
}

function clearAll() {
  document.getElementById('email-subject').value = '';
  document.getElementById('email-body').value = '';
  document.getElementById('char-count').textContent = '0 characters';
  resetResults();
}

function resetResults() {
  setEmpty('verdict-body');
  setEmpty('confidence-body', 'fa-chart-bar', 'Run analysis first');
  setEmpty('features-body', 'fa-list-check', 'No features extracted yet');
  setEmpty('tokens-body', 'fa-tag', 'Tokens appear after analysis');
  document.getElementById('reasoning-card').style.display = 'none';
}

function setEmpty(id, icon = 'fa-hourglass', msg = 'Awaiting analysis') {
  document.getElementById(id).innerHTML = `
    <div class="empty-state">
      <i class="fa-regular ${icon}"></i>
      <p>${msg}</p>
    </div>`;
}

function setLoading(id) {
  document.getElementById(id).innerHTML = `
    <div class="loading">
      <div class="spinner"></div>
      <span>Analyzing...</span>
    </div>`;
}

// ─── Main Analysis ────────────────────────────────────────────────────────────
async function analyzeEmail() {
  const subject = document.getElementById('email-subject').value.trim();
  const body = document.getElementById('email-body').value.trim();
  const fullText = subject ? `Subject: ${subject}\n\n${body}` : body;

  if (!fullText) {
    alert('Please enter some email content to analyze.');
    return;
  }

  const btn = document.getElementById('analyze-btn');
  btn.disabled = true;
  btn.innerHTML = '<div class="spinner"></div> Analyzing...';

  setLoading('verdict-body');
  setLoading('confidence-body');
  setLoading('features-body');
  setLoading('tokens-body');

  try {
    const res = await fetch('/analyze', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text: fullText, algorithm: currentAlgo })
    });

    if (!res.ok) throw new Error('Server error');
    const data = await res.json();

    renderVerdict(data);
    renderConfidence(data);
    renderFeatures(data);
    renderTokens(data);
    renderReasoning(data);
    addHistory(fullText, data);
    await refreshStats();

  } catch (err) {
    document.getElementById('verdict-body').innerHTML = `
      <div class="empty-state">
        <i class="fa-solid fa-circle-exclamation" style="color:#dc2626"></i>
        <p>Error: ${err.message}. Is the server running?</p>
      </div>`;
  } finally {
    btn.disabled = false;
    btn.innerHTML = '<i class="fa-solid fa-magnifying-glass-chart"></i> Analyze Email';
  }
}

function renderVerdict(data) {
  const isSpam = data.verdict === 'spam';
  document.getElementById('verdict-body').innerHTML = `
    <div class="verdict-banner ${data.verdict}">
      <div class="verdict-icon">
        <i class="fa-solid ${isSpam ? 'fa-triangle-exclamation' : 'fa-circle-check'}"></i>
      </div>
      <div>
        <div class="verdict-title">${isSpam ? 'SPAM DETECTED' : 'LEGITIMATE EMAIL'}</div>
        <div class="verdict-sub">${isSpam ? 'This email shows spam characteristics' : 'This email appears to be genuine'}</div>
      </div>
    </div>
    <div style="font-size:12px; color:#64748b; line-height:1.6; padding-top:6px;">
      Algorithm: <strong style="font-family:var(--ff-mono)">${data.algorithm}</strong>
    </div>`;
}

function renderConfidence(data) {
  const isSpam = data.verdict === 'spam';
  document.getElementById('confidence-body').innerHTML = `
    <div class="conf-number ${data.verdict}">${data.confidence}%</div>
    <div class="conf-bar">
      <div class="conf-fill ${data.verdict}" style="width:${data.confidence}%"></div>
    </div>
    <div class="conf-label">${isSpam ? 'Spam probability' : 'Legitimate probability'}</div>`;
}

function renderFeatures(data) {
  if (!data.features || !data.features.length) {
    setEmpty('features-body', 'fa-list-check', 'No features detected');
    return;
  }
  document.getElementById('features-body').innerHTML = data.features.map(f => `
    <div class="feature-row">
      <i class="feature-icon fa-solid ${f.type === 'spam' ? 'fa-arrow-trend-up' : 'fa-arrow-trend-down'}"
         style="color:${f.type === 'spam' ? '#dc2626' : '#16a34a'}"></i>
      <span class="feature-name">${f.name}</span>
      <div class="feature-bar-wrap">
        <div class="feature-bar ${f.type}" style="width:${Math.round(f.weight * 100)}%"></div>
      </div>
      <span class="feature-pct">${Math.round(f.weight * 100)}%</span>
    </div>
  `).join('');
}

function renderTokens(data) {
  const spamTags = (data.spam_tokens || []).map(t =>
    `<span class="token-tag spam">${t}</span>`).join('');
  const safeTags = (data.safe_tokens || []).map(t =>
    `<span class="token-tag safe">${t}</span>`).join('');

  document.getElementById('tokens-body').innerHTML = `
    ${spamTags ? `<div class="tokens-section">
      <div class="tokens-title">SPAM SIGNALS</div>
      <div class="token-cloud">${spamTags}</div>
    </div>` : ''}
    ${safeTags ? `<div class="tokens-section">
      <div class="tokens-title">SAFE SIGNALS</div>
      <div class="token-cloud">${safeTags}</div>
    </div>` : ''}
    ${!spamTags && !safeTags ? '<div class="empty-state"><i class="fa-solid fa-tag"></i><p>No notable tokens found</p></div>' : ''}`;
}

function renderReasoning(data) {
  document.getElementById('reasoning-card').style.display = 'block';
  document.getElementById('reasoning-algo').textContent = data.algorithm;
  document.getElementById('reasoning-text').textContent = data.reasoning;
  document.getElementById('raw-score').textContent = data.raw_score;
}

function addHistory(text, data) {
  analysisHistory.unshift({ text, ...data });
  const list = document.getElementById('history-list');
  list.innerHTML = analysisHistory.slice(0, 10).map((h, i) => `
    <div class="history-row" onclick="reloadHistory(${i})">
      <div class="history-dot ${h.verdict}"></div>
      <span class="history-preview">${h.text.substring(0, 70)}${h.text.length > 70 ? '...' : ''}</span>
      <span class="history-conf">${h.confidence}%</span>
    </div>
  `).join('');
}

function reloadHistory(i) {
  const h = analysisHistory[i];
  if (!h) return;
  document.getElementById('email-body').value = h.text;
}

function clearHistory() {
  analysisHistory = [];
  document.getElementById('history-list').innerHTML =
    '<div class="empty-state"><i class="fa-regular fa-clock"></i><p>No history yet</p></div>';
}

async function refreshStats() {
  try {
    const res = await fetch('/stats');
    const data = await res.json();
    document.getElementById('stat-total').textContent = data.total;
    document.getElementById('stat-spam').textContent = data.spam;
    document.getElementById('stat-safe').textContent = data.safe;
  } catch (_) {}
}

function updateStats() { refreshStats(); }

// Allow Enter+Ctrl to submit
document.addEventListener('keydown', e => {
  if (e.ctrlKey && e.key === 'Enter') analyzeEmail();
});

init();
