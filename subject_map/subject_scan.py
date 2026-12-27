"""Which experts the loaded model picks while it writes about each subject. Only reads the engine's memory
(the reader of the Activation trace tab, trace/trabalhador.py); no weight is touched.

usage: subject_scan.py PLAN.json OUT.jsonl      goes on from where it stopped
PLAN  {"tokens": n, "texts": [[subject, text], ...]}
OUT   one line per text: {"i": text, "n": tokens read, "seen": [per layer], "used": [[layer, expert, tokens], ...], "said": text}
Prints "passo k n" after every text.
"""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(HERE), os.path.join(os.path.dirname(HERE), 'trace')]
REST = .25                         # seconds between two texts


def read_text(reader, post, text, tokens):
    """The model writes `tokens` tokens after `text`; every step tells the experts of the token it has just read."""
    said = post('/apply-template', {'messages': [{'role': 'user', 'content': text}], 'reasoning_effort': 'none', 'chat_template_kwargs': {'enable_thinking': False}})['prompt']
    start, n, seen, used = len(said), 0, [0] * reader.C, {}
    for _ in range(tokens):
        r, _state, picked, _missing = reader.token({'prompt': said, 'n_predict': 1, 'temperature': 0, 'cache_prompt': True})
        if picked is not None:
            n += 1
            for layer, experts in enumerate(picked):
                seen[layer] += bool(experts)
                for e, _w in experts:
                    used[layer, e] = used.get((layer, e), 0) + 1
        if r.get('stopped_eos') or not r['content']:
            break
        said += r['content']
    return {'n': n, 'seen': seen, 'used': [[*k, v] for k, v in sorted(used.items())], 'said': said[start:]}


def done(out):
    """The texts already read. A line cut by a power loss is dropped."""
    got = {}
    if os.path.exists(out):
        with open(out, encoding='utf-8') as f:
            for line in f:
                try:
                    r = json.loads(line)
                    got[r['i']] = r
                except ValueError:
                    pass
    return got


def run(reader, post, plan, out, say=print, rest=REST):
    have, texts = done(out), plan['texts']
    with open(out + '.tmp', 'w', encoding='utf-8') as f:              # only whole lines, so that the next one starts on its own
        f.writelines(json.dumps(have[i], ensure_ascii=False) + '\n' for i in sorted(have))
    os.replace(out + '.tmp', out)
    k = len(have)
    with open(out, 'a', encoding='utf-8') as f:
        for i, (_subject, text) in enumerate(texts):
            if i in have:
                continue
            f.write(json.dumps({'i': i, **read_text(reader, post, text, plan['tokens'])}, ensure_ascii=False) + '\n')
            f.flush()
            k += 1
            say(f'passo {k} {len(texts)}', flush=True)
            time.sleep(rest)


def main():
    import live_weights as pv
    import trabalhador as t
    pid, model, begun = pv.achar_processo()
    if pv.info_motor(pid)[0] != 'gufo':
        raise SystemExit('Só dá para medir com o modelo rodando no gufo.')
    with open(sys.argv[1], encoding='utf-8') as f:
        plan = json.load(f)
    t.conecta(pid)
    route = t.achar(pid, begun)
    reader = t.Espia(route, plan['layers'])
    try:
        run(reader, t.post, plan, sys.argv[2])
    finally:
        reader.p.terminate()


if __name__ == '__main__':
    main()
