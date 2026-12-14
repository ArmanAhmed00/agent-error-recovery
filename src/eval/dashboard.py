"""Replay dashboard: one self-contained HTML page to step through runs game by game.

    python -m src.eval.dashboard --group finetune                      # runs of a group
    python -m src.eval.dashboard --runs logs/m1__forced_error__eval_ood_134/steps.jsonl ...
    python -m src.eval.dashboard --group levers --setting forced_error --out results/replay.html

Pick run A and (optionally) run B, then a game: both runs are shown side by side, one
row per step with the thought, the command and what came back. Steps are coloured by
outcome: invalid command (red), format error (orange), forced error (purple), the step
that solved the game (green); a ↺ marks an error corrected within the next two steps
(the evaluator's definition). Filters: games where A and B differ, games A failed, and
text search. Opens offline in any browser; nothing is loaded from the network.
"""

from __future__ import annotations

import argparse
import json
from itertools import groupby
from pathlib import Path
from typing import List

import yaml

from src.eval.compare import find_runs
from src.schema import DEFAULT_MAX_STEPS, validate_log
from src.tasks import REPO_ROOT, task_type_of


def _clip(s, n):
    if s is None:
        return None
    return s if len(s) <= n else s[:n] + "…"


def run_payload(path: Path, obs_chars: int, max_steps: int = DEFAULT_MAX_STEPS) -> dict:
    records = validate_log(path, max_steps=max_steps)
    games = {}
    for gid, steps in groupby(records, key=lambda r: r.game_id):
        steps = list(steps)
        rows = []
        for i, s in enumerate(steps):
            flag = "x" if s.forced_error else ("f" if s.format_error else ("v" if s.valid_action else "i"))
            corrected = (not s.valid_action) and any(
                n.valid_action and n.action != s.action for n in steps[i + 1: i + 3])
            text = s.thought if s.action is not None else s.raw_output  # a format error shows what was written
            rows.append([s.step, flag, _clip(text, 400), s.action, _clip(s.observation, obs_chars),
                         s.thinking_tokens, int(corrected)])
        try:
            ttype = task_type_of(gid)
        except (ValueError, IndexError):  # not an ALFWorld game id (test logs)
            ttype = "?"
        games[gid] = {"ok": int(steps[-1].success), "type": ttype, "steps": rows}
    r0 = records[0]
    return {"id": r0.run_id, "model": r0.model, "setting": r0.setting, "games": games}


PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Agent replay</title>
<style>
:root { --bg:#fbfbfa; --fg:#1d1d1b; --muted:#6b6b66; --line:#e3e2de; --card:#fff;
        --bad:#c8352b; --fmt:#c77a12; --forced:#7a3db8; --win:#1f8a4c; --sel:#eef3fb; }
@media (prefers-color-scheme: dark) { :root { --bg:#161614; --fg:#ecebe6; --muted:#9a9993; --line:#2e2d2a;
        --card:#1e1e1b; --sel:#22303f; } }
* { box-sizing:border-box; }
body { margin:0; font:14px/1.45 system-ui, -apple-system, Segoe UI, sans-serif; background:var(--bg); color:var(--fg); }
header { display:flex; flex-wrap:wrap; gap:12px; align-items:center; padding:12px 16px; border-bottom:1px solid var(--line); }
header h1 { font-size:16px; margin:0 12px 0 0; }
select, input { font:inherit; color:inherit; background:var(--card); border:1px solid var(--line); border-radius:6px; padding:4px 8px; }
label { color:var(--muted); font-size:13px; }
main { display:grid; grid-template-columns: 300px 1fr; height: calc(100vh - 58px); }
#games { overflow:auto; border-right:1px solid var(--line); }
.g { padding:6px 12px; border-bottom:1px solid var(--line); cursor:pointer; font-size:13px; }
.g:hover, .g.on { background:var(--sel); }
.g .t { color:var(--muted); font-size:12px; }
.mark { display:inline-block; width:18px; font-weight:600; }
.ok { color:var(--win); } .no { color:var(--bad); }
#view { overflow:auto; padding:12px 16px; }
#cols { display:grid; gap:16px; }
.col h2 { font-size:14px; margin:0 0 4px; }
.col .sum { color:var(--muted); font-size:12px; margin-bottom:8px; }
.st { background:var(--card); border:1px solid var(--line); border-left:4px solid var(--line); border-radius:6px; padding:6px 10px; margin-bottom:6px; }
.st.i { border-left-color:var(--bad); } .st.f { border-left-color:var(--fmt); }
.st.x { border-left-color:var(--forced); } .st.w { border-left-color:var(--win); }
.st .h { font-size:12px; color:var(--muted); }
.st .a { font-family: ui-monospace, Menlo, monospace; font-size:13px; }
.st .o { color:var(--muted); font-size:12.5px; white-space:pre-wrap; }
.tag { font-size:11px; padding:0 6px; border-radius:8px; margin-left:6px; color:#fff; }
.tag.i { background:var(--bad); } .tag.f { background:var(--fmt); } .tag.x { background:var(--forced); }
.tag.w { background:var(--win); } .tag.c { background:#2b6cb0; }
.empty { color:var(--muted); padding:24px; }
</style></head>
<body>
<header>
  <h1>Agent replay</h1>
  <label>A <select id="a"></select></label>
  <label>B <select id="b"></select></label>
  <label><input type="checkbox" id="diff"> A ≠ B only</label>
  <label><input type="checkbox" id="fail"> A failed only</label>
  <input id="q" placeholder="search game / text" size="22">
  <span id="count" class="t"></span>
</header>
<main><div id="games"></div><div id="view"><div class="empty">Pick a game on the left.</div></div></main>
<script id="data" type="application/json">__DATA__</script>
<script>
const RUNS = JSON.parse(document.getElementById('data').textContent);
const $ = (id) => document.getElementById(id);
const esc = (s) => (s == null ? '' : String(s)).replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
let current = null;
function fillSelect(sel, withNone) {
  sel.innerHTML = (withNone ? '<option value="">—</option>' : '') +
    RUNS.map((r, i) => `<option value="${i}">${esc(r.id)}</option>`).join('');
}
fillSelect($('a'), false); fillSelect($('b'), true);
if (RUNS.length > 1) $('b').value = '1';
function runOf(sel) { return sel.value === '' ? null : RUNS[+sel.value]; }
function gameText(g) { return g.steps.map(s => (s[2] || '') + ' ' + (s[3] || '') + ' ' + (s[4] || '')).join(' ').toLowerCase(); }
function listGames() {
  const A = runOf($('a')), B = runOf($('b')), q = $('q').value.toLowerCase().trim();
  const ids = Object.keys(A.games).filter(id => !B || B.games[id]);
  const shown = ids.filter(id => {
    const ga = A.games[id], gb = B ? B.games[id] : null;
    if ($('diff').checked && gb && ga.ok === gb.ok) return false;
    if ($('fail').checked && ga.ok) return false;
    if (q && !id.toLowerCase().includes(q) && !gameText(ga).includes(q) && !(gb && gameText(gb).includes(q))) return false;
    return true;
  });
  $('count').textContent = `${shown.length} / ${ids.length} games`;
  $('games').innerHTML = shown.map(id => {
    const ga = A.games[id], gb = B ? B.games[id] : null;
    const m = (g) => g ? `<span class="mark ${g.ok ? 'ok' : 'no'}">${g.ok ? '✓' : '✗'}</span>` : '';
    const name = id.split('/')[1] || id;
    return `<div class="g${id === current ? ' on' : ''}" data-id="${esc(id)}">${m(ga)}${m(gb)} ${esc(name)}<div class="t">${esc(ga.type)} · ${ga.steps.length}${gb ? ' / ' + gb.steps.length : ''} steps</div></div>`;
  }).join('');
  for (const el of document.querySelectorAll('.g')) el.onclick = () => { current = el.dataset.id; listGames(); show(); };
}
function column(run, id) {
  const g = run.games[id];
  if (!g) return `<div class="col"><h2>${esc(run.id)}</h2><div class="empty">not played</div></div>`;
  const n = (f) => g.steps.filter(s => s[1] === f).length;
  const think = g.steps.reduce((t, s) => t + (s[5] || 0), 0);
  const rows = g.steps.map((s, i) => {
    const win = g.ok && i === g.steps.length - 1;
    const cls = win ? 'w' : (s[1] === 'v' ? '' : s[1]);
    const tag = { i: 'invalid', f: 'format error', x: 'forced error' }[s[1]];
    return `<div class="st ${cls}"><div class="h">step ${s[0]}${tag ? `<span class="tag ${s[1]}">${tag}</span>` : ''}${s[6] ? '<span class="tag c">↺ corrected</span>' : ''}${win ? '<span class="tag w">solved</span>' : ''}${s[5] ? ` · ${s[5]} thinking tokens` : ''}</div>
      ${s[2] ? `<div>${esc(s[2])}</div>` : ''}
      ${s[3] ? `<div class="a">&gt; ${esc(s[3])}</div>` : ''}
      <div class="o">${esc(s[4])}</div></div>`;
  }).join('');
  return `<div class="col"><h2>${esc(run.id)}</h2><div class="sum">${esc(run.model)} · ${g.ok ? 'solved' : 'not solved'} in ${g.steps.length} steps · invalid ${n('i')} · format ${n('f')} · forced ${n('x')}${think ? ' · ' + think + ' thinking tokens' : ''}</div>${rows}</div>`;
}
function show() {
  if (!current) return;
  const A = runOf($('a')), B = runOf($('b'));
  const cols = [A, B].filter(Boolean);
  $('view').innerHTML = `<div class="t" style="margin-bottom:8px">${esc(current)}</div><div id="cols" style="grid-template-columns:repeat(${cols.length}, 1fr)">${cols.map(r => column(r, current)).join('')}</div>`;
}
for (const id of ['a', 'b', 'diff', 'fail']) $(id).onchange = () => { listGames(); show(); };
$('q').oninput = listGames;
listGames();
</script></body></html>
"""


def build_html(runs: List[dict]) -> str:
    data = json.dumps(runs, separators=(",", ":")).replace("</", "<\\/")
    return PAGE.replace("__DATA__", data)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--group", default=None, help="group in configs/experiments.yaml")
    ap.add_argument("--runs", nargs="+", default=None, help="explicit steps.jsonl files")
    ap.add_argument("--setting", choices=["normal", "forced_error"], default=None, help="only this setting")
    ap.add_argument("--obs-chars", type=int, default=600, help="observations are cut to this length")
    ap.add_argument("--logs-dir", default=str(REPO_ROOT / "logs"))
    ap.add_argument("--experiments", default=str(REPO_ROOT / "configs" / "experiments.yaml"))
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    if args.runs:
        paths = [Path(p) for p in args.runs]
        name = "runs"
    elif args.group:
        exp = yaml.safe_load(open(args.experiments))
        conds = exp["groups"][args.group]["conditions"]
        found = find_runs(Path(args.logs_dir), conds)
        paths = [found[(c, s)] for c in conds for s in ("normal", "forced_error") if (c, s) in found]
        name = args.group
    else:
        raise SystemExit("pass --group or --runs")
    runs = [run_payload(p, args.obs_chars) for p in paths]
    if args.setting:
        runs = [r for r in runs if r["setting"] == args.setting]
    if not runs:
        raise SystemExit("no runs to show")
    out = Path(args.out) if args.out else REPO_ROOT / "results" / f"replay_{name}.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(build_html(runs), encoding="utf-8")
    print(f"{len(runs)} runs -> {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
