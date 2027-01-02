"""Atomic, step-keyed validation history and offline HTML progress report."""
from html import escape
import json
from pathlib import Path

from .utils.io import atomic_write_json, atomic_write_text


def _pct(value):
    return "—" if value is None else f"{value:.2%}"


def _language_rows(record):
    for lang, row in sorted(record["languages"].items()):
        gate = row["gate"]
        yield [escape(lang), f'{row["support"]:,}', _pct(row["flat"]), _pct(row["sequence"]),
               _pct(row["teacher_forced"]), str(gate["multi"]), _pct(gate["precision"]),
               _pct(gate["recall"]), _pct(gate["f1"]), _pct(gate["false_multiple"]),
               str(gate["double"]), _pct(gate["pair_exact"])]


def _table(headings, rows):
    head = "".join(f"<th>{col}</th>" for col in headings)
    body = "".join("<tr>" + "".join(f"<td>{col}</td>" for col in row) + "</tr>" for row in rows)
    return f"<div><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>"


def _chart(series, transitions):
    start, end = series[0]["step"], series[-1]["step"]

    def x(step):
        return 48 + 804 * (step - start) / max(1, end - start)

    svg = ['<svg viewBox="0 0 900 238" role="img" aria-label="Validation history">',
           '<rect x="48" y="10" width="804" height="180" fill="#f5f8fa"/>']
    for v in (0, 50, 100):
        y = 190 - 1.8 * v
        svg.append(f'<text x="1" y="{y+5}">{v}%</text><path d="M48 {y}H852" stroke="#d6e3e6"/>')
    for step in sorted({start, end}):
        svg.append(f'<text x="{x(step)}" y="212" text-anchor="middle">{step:,}</text>')
    for event in transitions:
        for field, dash in (("decision_step", "4 3"), ("effective_step", "none")):
            step = event.get(field)
            if step is None:
                continue
            if start <= step <= end:
                svg.append(f'<path d="M{x(step)} 10V190" stroke="#925c30" stroke-dasharray="{dash}">'
                           f'<title>{field} {step:,}</title></path>')
    for key, label, color in (("sequence", "Sequence", "#116a70"), ("f1", "Gate F1", "#593aa8"),
                              ("pair_exact", "Pair exact", "#be5117")):
        prev = None
        for item in series:
            value = item.get(key, item["gate"].get(key))
            if value is None:
                prev = None
                continue
            a, b = x(item["step"]), 190 - 180 * value
            if prev:
                svg.append(f'<path d="M{prev}L{a} {b}" stroke="{color}" stroke-width="2"/>')
            svg.append(f'<circle cx="{a}" cy="{b}" r="3" fill="{color}"><title>'
                       f'{label} at {item["step"]:,} · {_pct(value)}</title></circle>')
            prev = f"{a} {b}"
    return "".join(svg) + ('</svg><strong>Sequence</strong> · <span style="color:#593aa8">Gate F1</span> · '
                           '<span style="color:#be5117">Pair exact</span> · Dashed lines mark decisions, '
                           'solid vertical lines mark first effective updates.')


def _render(run, records):
    latest = records[-1]
    sections = []
    for kind in ("Full", "Panel"):
        series = [r for r in records if r["kind"] == kind]
        if not series:
            continue
        r = series[-1]
        sections.append(f'<h2>{kind} validation · step {r["step"]:,} · {r["support"]:,} rows</h2>')
        sections.append(_table(
            ["Language", "Rows", "Flat", "Sequence", "Teacher forced", "Multi", "Precision",
             "Recall", "Gate F1", "False extra", "Pairs", "Pair exact"], _language_rows(r)))
        sections.append("<h3>History</h3>")
        sections.append(_chart(series, latest["transitions"]))
        rows = []
        for item in series:
            g = item["gate"]
            rows.append([f'{item["step"]:,}', _pct(item["quota"]), item["accumulation"],
                         _pct(item.get("stage_share")), _pct(item.get("flat")),
                         _pct(item["sequence"]), _pct(item.get("language_macro")), _pct(g["f1"]), _pct(g["double_recall"]),
                         _pct(g["code_recall"]), _pct(g["pair_exact"]), _pct(g["false_multiple"]),
                         escape(item["decision"])])
        sections.append(_table(["Step", "Quota", "Accum.", "Actual", "Flat", "Sequence", "Language mean (50+)", "Gate F1", "Pairs detected",
                                "Code recall", "Pair exact", "False extra", "Action"], rows))
    transitions = "".join(
        f'<li>{event["action"]} decided at {event["decision_step"]:,}, applied after '
        f'{event["after_step"]:,} updates · quota {_pct(event["quota"])}</li>'
        for event in latest["transitions"])
    return f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PST2 progress</title><style>
body{{margin:3% auto;padding:0 2%;max-width:1250px;font:15px/1.5 system-ui;color:#163342}}
h1,h2{{letter-spacing:-.025em}}h2{{margin-top:2em}}div{{overflow:auto}}
table{{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}}
th,td{{padding:.55em;text-align:right;white-space:nowrap;border-bottom:1px solid #d7e5e4}}
th{{background:#e4f3f0}}th:first-child,td:first-child{{text-align:left}}
p{{max-width:85ch}}strong{{color:#087067}}</style>
<h1>PST2 · {latest["step"]:,} updates</h1><p>{escape(run)}</p>
<p><strong>{escape(latest["decision"])}</strong> {escape(", ".join(latest["reasons"]))}</p>
<ul>{transitions}</ul>
<p>Sequence measures exact sets from free decoding. Flat measures exact sets from the linear head.
Teacher forcing supplies the correct prefix. Gate scores measure detection of multiple occupations.
Actual is the observed multiple share in this stage. False extra is the share of singles predicted as multiple. A dash means insufficient data.</p>
{''.join(sections)}</html>"""


def record_validation(save_dir, step, micro, report, lang_metrics, split, schedule, lr,
                      curriculum, seconds, promoted):
    folder = Path(save_dir)
    destination = folder / "validation_history.json"
    rows = json.loads(destination.read_text(encoding="utf-8")) if destination.exists() else []
    full = report.is_full_validation
    overall = report.metrics["overall"]
    languages = {}
    for lang, data in report.metrics["by_lang"].items():
        teacher = lang_metrics.get(f"seq_acc_{lang}")
        languages[lang] = dict(
            support=data["support"], gate=data["gate"], flat=lang_metrics.get(f"flat_exact_{lang}"),
            flat_support=lang_metrics.get(f"flat_support_{lang}", 0),
            sequence=data["exact_set_match_end_to_end"] if data["support"] else None,
            teacher_forced=teacher / 100 if teacher is not None and lang_metrics.get(f"count_{lang}") else None,
        )
    row = dict(run=folder.name, split=split, step=step, micro_step=micro, seconds=seconds,
               kind="Full" if full else "Panel", support=overall["support"],
               panel=(report.panel_metadata or {}).get("fingerprint_sha256"),
               languages=languages, gate=overall["gate"], promoted=promoted,
               flat=lang_metrics.get("flat_exact_overall"),
               teacher_forced=lang_metrics.get("teacher_forced_overall"),
               dispositions=overall.get("dispositions", {}),
               sequence=overall["exact_set_match_end_to_end"], single_exact=overall["single_target_exact_set_accuracy"],
               learning_rate=lr, accumulation=schedule.get("grad_accum_steps"),
               quota=None, decision="Fixed", reasons=[], transitions=[])
    supported = [v["sequence"] for v in languages.values()
                 if v["support"] >= 50 and v["sequence"] is not None]
    row.update(language_macro=sum(supported)/len(supported) if supported else None,
               language_macro_count=len(supported))
    if curriculum:
        c = curriculum
        row.update(quota=c.quota, stage=c.stage, draws=c.draws, multi_draws=c.multi_draws,
                   realized_share=c.multi_draws / c.draws if c.draws else None,
                   stage_share=c.stage_multi_draws / c.stage_draws if c.stage_draws else None,
                   stage_draws=c.stage_draws, stage_multi_draws=c.stage_multi_draws,
                   attempted_updates=c.attempts, skipped_updates=c.attempts - step,
                   next_eval=c.next_eval, consecutive_skips=c.skips,
                   decision=(c.pause or c.pending or "Hold") if full else "Monitor",
                   reasons=c.reasons if full else [], transitions=c.transitions)
    rows = [old for old in rows if old["step"] < step and old["split"] == split] + [row]
    atomic_write_json(rows, destination)
    atomic_write_text(_render(folder.name, rows), folder / "progress.html")
