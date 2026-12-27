"""One self-contained HTML page from a list of blocks, so every app's report looks the same. No scripts, no network.

page(title, subtitle, blocks) -> html text
blocks:
    ('verdict', word, sentence, tone)                tone: good | warn | bad | plain
    ('cards', [(label, value, note), ...])
    ('table', title, [headers], [[cells], ...])      a cell may be (text, tone)
    ('bars', title, [(label, fraction 0..1, note), ...])
    ('text', title, paragraph)
"""
import html

CSS = """
:root{--bg:#0e1420;--panel:#161f30;--line:#27344d;--text:#e6ecf7;--dim:#93a3c2;--good:#5fe08a;--warn:#ffa64d;--bad:#ff6b6b;--accent:#5fd0ff}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:15px/1.5 system-ui,Segoe UI,sans-serif}
main{max-width:1080px;margin:0 auto;padding:28px 20px 60px}h1{font-size:24px;margin:0 0 4px}h2{font-size:16px;margin:28px 0 10px;color:var(--accent)}
.sub{color:var(--dim);margin-bottom:20px}.verdict{border:1px solid var(--line);border-left:5px solid var(--dim);background:var(--panel);border-radius:8px;padding:14px 18px;margin:14px 0}
.verdict b{font-size:20px;margin-right:10px}.good{color:var(--good)}.warn{color:var(--warn)}.bad{color:var(--bad)}.plain{color:var(--text)}
.verdict.good{border-left-color:var(--good)}.verdict.warn{border-left-color:var(--warn)}.verdict.bad{border-left-color:var(--bad)}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px}.card{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:12px 14px}
.card .v{font-size:22px;font-weight:600}.card .l{color:var(--dim);font-size:13px}.card .n{color:var(--dim);font-size:12px;margin-top:2px}
table{width:100%;border-collapse:collapse;background:var(--panel);border:1px solid var(--line);border-radius:8px;overflow:hidden}
th,td{text-align:left;padding:7px 10px;border-bottom:1px solid var(--line);font-size:14px;vertical-align:top}th{color:var(--dim);font-weight:500}
tr:last-child td{border-bottom:0}.bar{display:grid;grid-template-columns:22% 1fr 34%;gap:10px;align-items:center;margin:5px 0}
.track{background:var(--line);border-radius:4px;height:12px;overflow:hidden}.fill{background:var(--accent);height:100%}.note{color:var(--dim);font-size:13px}
p{margin:6px 0;color:var(--text)}code{background:var(--panel);padding:1px 5px;border-radius:4px}
"""


def _cell(c):
    if isinstance(c, tuple):
        return f'<td class="{html.escape(c[1])}">{html.escape(str(c[0]))}</td>'
    return f'<td>{html.escape(str(c))}</td>'


def page(title, subtitle, blocks):
    out = [f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
           f'<title>{html.escape(title)}</title><style>{CSS}</style></head><body><main>',
           f'<h1>{html.escape(title)}</h1><div class="sub">{html.escape(subtitle)}</div>']
    for b in blocks:
        kind = b[0]
        if kind == 'verdict':
            tone = b[3] if len(b) > 3 else 'plain'
            out.append(f'<div class="verdict {tone}"><b class="{tone}">{html.escape(str(b[1]))}</b>{html.escape(str(b[2]))}</div>')
        elif kind == 'cards':
            out.append('<div class="cards">' + ''.join(
                f'<div class="card"><div class="l">{html.escape(str(l))}</div><div class="v">{html.escape(str(v))}</div>'
                f'<div class="n">{html.escape(str(n))}</div></div>' for l, v, n in b[1]) + '</div>')
        elif kind == 'table':
            out.append(f'<h2>{html.escape(b[1])}</h2><table><tr>' + ''.join(f'<th>{html.escape(str(h))}</th>' for h in b[2]) + '</tr>'
                       + ''.join('<tr>' + ''.join(_cell(c) for c in row) + '</tr>' for row in b[3]) + '</table>')
        elif kind == 'bars':
            out.append(f'<h2>{html.escape(b[1])}</h2>' + ''.join(
                f'<div class="bar"><div>{html.escape(str(l))}</div><div class="track"><div class="fill" style="width:{max(0.0, min(1.0, float(f))) * 100:.1f}%"></div></div>'
                f'<div class="note">{html.escape(str(n))}</div></div>' for l, f, n in b[2]))
        elif kind == 'text':
            out.append(f'<h2>{html.escape(b[1])}</h2><p>{html.escape(str(b[2]))}</p>')
    out.append('</main></body></html>')
    return '\n'.join(out)
