// 日付の入力欄とカレンダー。
// 端末付属のカレンダー（input type=date）は「年月を選ぶ画面」と「日を選ぶ画面」が切り替わる作りで、年月を変えるたびに
// 戻る操作が要る。アプリ側からは変えられないので、年・月・日を1画面に並べたものを使う。PC でも携帯でも同じ見た目。
// 値は隠しの input（YYYY-MM-DD / YYYY-MM）に入れ、選んだら input と change を発生させる（以前の日付欄と同じ扱いができる）
import { today, wareki, warekiOf } from './data.js';

const WD = ['日', '月', '火', '水', '木', '金', '土'];
const pad = n => String(n).padStart(2, '0');
const lastDay = (y, m) => new Date(y, m, 0).getDate();
const parse = v => { const [y, m, d] = String(v || '').split('-').map(Number); return y && m ? { y, m, d: d || 0 } : null; };
const esc = s => String(s ?? '').replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
const show = (v, month) => {
  const p = parse(v);
  if (!p) return '';
  return month ? `${p.y}年${p.m}月` : `${p.y}/${p.m}/${p.d} (${WD[new Date(p.y, p.m - 1, p.d).getDay()]})`;
};
const face = (v, month) => `<i class="ti ti-calendar" aria-hidden="true"></i><span${v ? '' : ' class="none"'}>${show(v, month) || '選ぶ'}</span>`;

/** 日付欄の HTML（.field の中に置く）。month=true で年月だけ */
export const dateInput = (name, value, month = false) =>
  `<input type="hidden" name="${esc(name)}" value="${esc(value)}" data-dp="${month ? 'month' : 'date'}"><button type="button" class="dp-btn" data-dp-open aria-haspopup="dialog">${face(value, month)}</button><div class="tiny wareki-hint" data-wareki-hint>${esc(warekiOf(value))}</div>`;

// レシートの読み取りなどで値が入ったときも、表示と和暦を合わせる
document.addEventListener('input', e => {
  const t = e.target;
  if (!t.matches?.('[data-dp]')) return;
  t.parentElement.querySelector('[data-dp-open]').innerHTML = face(t.value, t.dataset.dp === 'month');
  t.parentElement.querySelector('[data-wareki-hint]').textContent = warekiOf(t.value);
});
document.addEventListener('click', e => {
  const b = e.target.closest?.('[data-dp-open]');
  if (b) openPicker(b.parentElement.querySelector('[data-dp]'), b);
});

function openPicker(input, opener) {
  const month = input.dataset.dp === 'month';
  const label = input.parentElement.querySelector('label')?.textContent || '日付';
  const now = parse(today());
  const init = parse(input.value);
  let { y, m } = init || now;
  let day = init ? init.d : 0;          // 選んでいる日。月を変えても同じ日を選んだままにする（31日→30日の月は末日）
  let picked = !!init;                  // 年月だけの欄で、月を選んだか
  const cur = () => Math.min(day, lastDay(y, m));
  const value = () => month ? (picked ? `${y}-${pad(m)}` : '') : (day ? `${y}-${pad(m)}-${pad(cur())}` : '');

  const ov = document.createElement('div');
  ov.className = 'dp-wrap';
  const draw = focus => {
    const years = [];
    for (let i = Math.max(now.y + 10, y); i >= Math.min(1970, y); i--) years.push(i);
    const first = new Date(y, m - 1, 1).getDay(), v = value();
    ov.innerHTML = `<div class="dp" role="dialog" aria-modal="true" aria-label="${esc(label)}">
      <div class="dp-head"><b>${esc(label)}</b><button type="button" class="dp-x" data-x aria-label="閉じる"><i class="ti ti-x" aria-hidden="true"></i></button></div>
      <div class="dp-year"><button type="button" data-y="-1" aria-label="前の年"><i class="ti ti-chevron-left" aria-hidden="true"></i></button>
        <label><select aria-label="年">${years.map(i => `<option value="${i}" ${i === y ? 'selected' : ''}>${i}年（${wareki(i)}）</option>`).join('')}</select></label>
        <button type="button" data-y="1" aria-label="次の年"><i class="ti ti-chevron-right" aria-hidden="true"></i></button></div>
      <div class="dp-months">${Array.from({ length: 12 }, (_, i) => `<button type="button" data-m="${i + 1}" ${i + 1 === m && (!month || picked) ? 'class="on" aria-pressed="true"' : ''}>${i + 1}月</button>`).join('')}</div>
      ${month ? '' : `<div class="dp-days">${WD.map(w => `<span>${w}</span>`).join('')}${Array.from({ length: lastDay(y, m) }, (_, i) => {
        const d = i + 1, cls = [day && d === cur() ? 'on' : '', y === now.y && m === now.m && d === now.d ? 'now' : ''].join(' ').trim();
        return `<button type="button" data-d="${d}" aria-label="${m}月${d}日" ${cls ? `class="${cls}"` : ''} ${d === 1 ? `style="grid-column:${first + 1}"` : ''}>${d}</button>`;
      }).join('')}</div>`}
      <div class="dp-foot"><button type="button" class="btn" data-clear>空にする</button>${month ? '' : '<button type="button" class="btn" data-today>今日</button>'}
        <button type="button" class="btn primary" data-ok ${v ? '' : 'disabled'}>${v ? `${show(v, month)} に決定` : month ? '月を選択' : '日を選択'}</button></div></div>`;
    if (focus) ov.querySelector(focus)?.focus({ preventScroll: true });
  };
  const close = () => { ov.remove(); document.removeEventListener('keydown', onKey, true); if (opener.isConnected) opener.focus({ preventScroll: true }); };
  const commit = v => {
    close();
    if (input.value === v) return;
    input.value = v;
    for (const t of ['input', 'change']) input.dispatchEvent(new Event(t, { bubbles: true }));
  };
  const onKey = e => {
    if (e.key === 'Escape') { e.preventDefault(); e.stopPropagation(); return close(); }   // 下の入力画面は閉じない
    if (e.key === 'Tab') {   // カレンダーの外へ移らない
      const f = [...ov.querySelectorAll('button:not(:disabled), select')], i = f.indexOf(document.activeElement);
      if (i < 0 || (e.shiftKey ? i === 0 : i === f.length - 1)) { e.preventDefault(); f[e.shiftKey ? f.length - 1 : 0].focus(); }
      return;
    }
    const step = { ArrowLeft: -1, ArrowRight: 1, ArrowUp: -7, ArrowDown: 7 }[e.key];
    if (!step || month || document.activeElement?.tagName === 'SELECT') return;
    e.preventDefault();
    const t = new Date(y, m - 1, (day ? cur() : (y === now.y && m === now.m ? now.d : 1)) + (day ? step : 0));
    y = t.getFullYear(); m = t.getMonth() + 1; day = t.getDate();
    draw(`[data-d="${day}"]`);
  };
  ov.addEventListener('click', e => {
    e.stopPropagation();
    if (e.target === ov) return close();
    const b = e.target.closest('button');
    if (!b) return;
    const s = b.dataset;
    if ('x' in s) return close();
    if (s.y) { y += Number(s.y); return draw(`[data-y="${s.y}"]`); }
    if (s.m) { m = Number(s.m); picked = true; return month ? commit(value()) : draw(`[data-m="${m}"]`); }
    if (s.d) { day = Number(s.d); return commit(value()); }
    if ('today' in s) return commit(today());
    if ('clear' in s) return commit('');
    if ('ok' in s) return commit(value());
  });
  ov.addEventListener('change', e => { e.stopPropagation(); y = Number(e.target.value); draw('select'); });
  ov.addEventListener('input', e => e.stopPropagation());
  document.addEventListener('keydown', onKey, true);
  document.body.appendChild(ov);
  draw(month ? 'select' : day ? `[data-d="${day}"]` : '[data-x]');
}
