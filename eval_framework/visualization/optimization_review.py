"""Offline review pages with a score-free participant view."""
from __future__ import annotations

import base64
import json


_STYLE = """
* { box-sizing: border-box }
body { margin: 0 auto; max-width: 1280px; padding: 1.5rem; background: #f5f7f9;
       color: #172633; font: 16px/1.6 system-ui, sans-serif }
h1,h2,h3 { line-height: 1.3; margin: .4rem 0 }
p { margin: .55rem 0 }
.controls,.cards { display: flex; flex-wrap: wrap; gap: .75rem; align-items: flex-start }
.cards { margin: 1rem 0; justify-content: center }
article { flex: 1 1 245px; max-width: 350px; padding: .8rem; background: white;
          border: 1px solid #d5dfe6; border-radius: .55rem; text-align: center }
article img { width: 100%; aspect-ratio: 1; object-fit: contain; display:block; margin: .6rem auto }
button, select, input { font: inherit; padding: .35rem .65rem; border: 1px solid #6b8294;
                       color: #172633; background: white; border-radius: .35rem }
button { cursor: pointer }
button[aria-pressed=true] { background: #12627a; color: white; border-color: #12627a }
button:disabled { cursor: default; opacity: .48 }
:focus-visible { outline: 3px solid #c66322; outline-offset: 3px }
table { width: 100%; border-collapse: collapse }
th,td { padding: .15rem .4rem; border-bottom: 1px solid #d5dfe6 }
td { text-align: left; font-variant-numeric: tabular-nums }
.meta { color: #465f6e; font-size: .9rem }
[hidden] { display: none !important }
"""

_CARD_SCRIPT = """
const el = id => document.getElementById(id);
function card(title, src, context) {
    const pane = document.createElement('article');
    const h = document.createElement('h3');
    h.textContent = title;
    pane.append(h);
    if (src) {
        const img = document.createElement('img');
        img.src = src;
        img.alt = title;
        pane.append(img);
    } else {
        const status = document.createElement('p');
        status.textContent = context;
        pane.append(status);
    }
    return pane;
}
"""


def _page(title, body, data, script):
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(',', ':')).replace('<', '\\u003c')
    return f"""<!doctype html>
<html lang="fa" dir="rtl"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title><style>{_STYLE}</style>
<body><h1>{title}</h1>{body}
<script id="payload" type="application/json">{payload}</script>
<script>const data = JSON.parse(document.getElementById('payload').textContent);
{_CARD_SCRIPT}
{script}</script></body></html>
"""


def blind_html(study_id, trials, images):
    """Include just opaque trial/image IDs and the pixels participants see."""
    data = {'study': study_id, 'trials': trials,
            'images': {key: 'data:image/png;base64,' + base64.b64encode(path.read_bytes()).decode('ascii')
                       for key, path in images.items()}}
    body = """
<p>هر دو نما را با تصویر هدف مقایسه کنید. اگر تفاوت معناداری نمی‌بینید، گزینهٔ «برابر» را بزنید.</p>
<form id="login" class="controls">
  <label for="participant">شناسهٔ شخصی ثابت</label>
  <input id="participant" dir="ltr" required maxlength="40" autocomplete="off">
  <button type="submit">شروع یا ادامه</button>
</form>
<p id="status" role="status"></p>
<section id="review" hidden>
  <div class="controls">
    <button id="prev" type="button">نمونهٔ قبلی</button>
    <button id="next" type="button">نمونهٔ بعدی</button>
    <button id="export" type="button">دانلود رأی‌ها (CSV)</button>
  </div>
  <div id="cards" class="cards" dir="ltr"></div>
  <div class="controls" id="choices">
    <button data-choice="A" type="button">نمای A نزدیک‌تر است</button>
    <button data-choice="B" type="button">نمای B نزدیک‌تر است</button>
    <button data-choice="tie" type="button">برابر / تفاوت قابل‌تشخیص نیست</button>
  </div>
</section>
"""
    script = r"""
let order = [], cursor = 0, responses = {}, participant = '', key = '', storage = true;
const buttons = [...el('choices').querySelectorAll('button')];
function shuffle(items, tag) {
    let state = 2166136261;
    for (const char of tag) state = Math.imul(state ^ char.codePointAt(0), 16777619) >>> 0;
    const output = [...items];
    for (let i = output.length - 1; i > 0; i--) {
        state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
        const j = state % (i + 1);
        [output[i], output[j]] = [output[j], output[i]];
    }
    return output;
}
function show() {
    const trial = order[cursor];
    el('status').textContent = 'نمونهٔ ' + (cursor + 1) + ' از ' + order.length
        + ' · ثبت‌شده ' + Object.keys(responses).length + (storage ? '' : ' · برای نگهداری رأی‌ها CSV بگیرید.');
    el('cards').replaceChildren(card('نمای هدف', data.images[trial.target]),
        card('نمای A', data.images[trial.A]), card('نمای B', data.images[trial.B]));
    buttons.forEach(button => button.setAttribute('aria-pressed', String(responses[trial.id] === button.dataset.choice)));
    el('prev').disabled = cursor === 0;
    el('next').disabled = cursor === order.length - 1;
    el('export').disabled = Object.keys(responses).length === 0;
}
el('login').addEventListener('submit', event => {
    event.preventDefault();
    participant = el('participant').value.trim();
    if (!/^[\p{L}\p{N}_-]{1,40}$/u.test(participant)) {
        el('status').textContent = 'برای شناسه فقط حرف، عدد، خط فاصله یا زیرخط وارد کنید.';
        return;
    }
    key = 'camera-review:' + data.study + ':' + participant;
    order = shuffle(data.trials, data.study + ':' + participant);
    try {
        const saved = JSON.parse(localStorage.getItem(key) || '{}');
        responses = Object.fromEntries(order.filter(t => ['A', 'B', 'tie'].includes(saved?.[t.id]))
            .map(t => [t.id, saved[t.id]]));
    } catch { storage = false; }
    cursor = Math.max(0, order.findIndex(trial => !(trial.id in responses)));
    el('login').hidden = true;
    el('review').hidden = false;
    show();
});
el('prev').onclick = () => { cursor--; show(); };
el('next').onclick = () => { cursor++; show(); };
buttons.forEach(button => button.onclick = () => {
    responses[order[cursor].id] = button.dataset.choice;
    try { localStorage.setItem(key, JSON.stringify(responses)); } catch { storage = false; }
    if (cursor < order.length - 1) cursor++;
    show();
});
el('export').onclick = () => {
    const rows = [['study_id', 'participant_id', 'trial_id', 'choice'],
        ...order.filter(t => t.id in responses).map(t => [data.study, participant, t.id, responses[t.id]])];
    const csv = rows.map(row => row.join(',')).join('\n') + '\n';
    const url = URL.createObjectURL(new Blob([csv], {type:'text/csv;charset=utf-8'}));
    const link = document.createElement('a');
    link.href = url; link.download = 'ratings-' + participant + '.csv';
    document.body.append(link); link.click(); link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
};
"""
    return _page('داوری کورِ شباهت نماها', body, data, script)


def reveal_html(cases, metrics, ready):
    body = """
<p>این صفحه برای بررسی بعد از ثبت رأی‌هاست. اعداد از اجرای اصلی خوانده شده‌اند.
علامت «—» یعنی اجرای اصلی برای آن معیار امتیازی ثبت نکرده است.</p>
<div class="controls"><label>نمونه <select id="case"></select></label>
<label>گام <select id="step"></select></label></div>
<p id="detail" class="meta"></p>
<div id="reference" class="cards"></div><div id="outputs" class="cards"></div>
"""
    script = """
function setOptions(select, values) {
    select.replaceChildren(...values.map(([value, name]) => new Option(name, value)));
}
function showCard(title, id, scores, status) {
    const view = id && data.ready.includes(id) ? 'views/' + id + '.png' : null;
    const pane = card(title, view, id ? 'تصویر موجود نیست' : 'نمای نامعتبر در اجرای ذخیره‌شده');
    if (status) {
        const meta = document.createElement('p');
        meta.className = 'meta';
        meta.textContent = status;
        pane.append(meta);
    }
    if (!scores || !view) return pane;
    const table = document.createElement('table');
    for (const [name, higher] of Object.entries(data.metrics)) {
        const row = table.insertRow();
        const head = document.createElement('th');
        head.scope = 'row';
        head.append(document.createTextNode(name + (higher ? ' ↑' : ' ↓')));
        row.append(head);
        const value = row.insertCell();
        value.dir = 'ltr'; value.textContent = scores[name] == null ? '—' : scores[name].toFixed(5);
    }
    pane.append(table);
    return pane;
}
function warning(state) {
    return state === 'drift' ? 'با امتیاز پیکسلی اجرای اصلی هم‌خوان نیست؛ امتیازهای موجود متعلق به اجرای اصلی‌اند.'
           : state === 'unchecked' ? 'تطابق با اجرای اصلی از روی خطای پیکسلی بررسی نشده است.' : '';
}
function showStep() {
    const caseData = data.cases[Number(el('case').value)];
    const step = caseData.steps[Number(el('step').value)];
    el('detail').textContent = 'دیتاست ' + caseData.dataset + ' · شناسهٔ ' + caseData.sample_uid
        + ' · دشواری ' + caseData.difficulty + ' · گام ' + step.step;
    el('reference').replaceChildren(showCard('نمای هدف', caseData.target),
        showCard('نمای شروع', caseData.initial, caseData.initial_scores, warning(caseData.initial_check)));
    el('outputs').replaceChildren(...step.outputs.map(out =>
        showCard('تابع ' + out.method, out.view, out.scores, warning(out.check) || out.loss_key)));
}
function showCase() {
    const caseData = data.cases[Number(el('case').value)];
    setOptions(el('step'), caseData.steps.map((step, index) => [index, 'گام ' + step.step]));
    el('step').value = String(caseData.steps.length - 1);
    showStep();
}
setOptions(el('case'), data.cases.map((item, index) => [index, 'نمونهٔ ' + item.sample_uid]));
el('case').onchange = showCase;
el('step').onchange = showStep;
showCase();
"""
    return _page('بازبینی خروجی‌ها و امتیازها', body, {'cases': cases, 'metrics': metrics, 'ready': sorted(ready)}, script)
