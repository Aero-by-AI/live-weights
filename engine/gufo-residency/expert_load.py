#!/usr/bin/env python3
"""A repeatable workload to trace: labelled prompts sent to a chat server.

    python3 expert_load.py --url http://127.0.0.1:8080 --control DIR
                           [--prompts prompts.json] [--root GUFO_CHECKOUT]

Starts the expert trace in the control directory DIR, sends the prompts one at
a time at temperature 0, stops the trace and writes `labels.json` beside it for
expert_usage.py. Send nothing else to the server meanwhile: labels follow the
order of the requests. Without --control it only sends the prompts.

The prompts file is a list of objects:

    label        group in the analysis (required)
    prompt       the user message, or `messages` for a whole conversation
    system       system message
    files        text files to put before the prompt, relative to --root
    max_chars    cut the files' text to this length
    max_tokens   default 256
    thinking     true or false; unset leaves the server's default
    tools        OpenAI tool definitions

Half of each label's prompts run label by label, then the other half with the
labels interleaved, which shows what changing the subject costs. Standard
library only.
"""
import argparse
import json
from pathlib import Path
import sys
import time
import urllib.error
import urllib.request


def request(url, body=None, timeout=600):
    data = None if body is None else json.dumps(body).encode()
    with urllib.request.urlopen(urllib.request.Request(url, data, {"content-type": "application/json"}), timeout=timeout) as r:
        return json.load(r)


def status(control):
    try:
        lines = (control / "status").read_text().splitlines()
    except OSError:
        return {}
    return dict(line.partition(" ")[::2] for line in lines if not line.startswith("layer "))


def set_trace(control, on):
    (control / "trace").write_text("1\n" if on else "0\n")
    deadline = time.monotonic() + 10
    while status(control).get("trace") != ("on" if on else "off"):
        if time.monotonic() > deadline:
            raise RuntimeError(f"the server did not turn the trace {'on' if on else 'off'}: {status(control)}")
        time.sleep(0.05)


def ordered(prompts):
    """Label by label for each label's first half, then interleaved."""
    groups = {}
    for p in prompts:
        groups.setdefault(p["label"], []).append(p)
    first = [p for g in groups.values() for p in g[:(len(g) + 1) // 2]]
    rest = [g[(len(g) + 1) // 2:] for g in groups.values()]
    return first + [g[i] for i in range(max(map(len, rest))) for g in rest if i < len(g)]


def body_of(p, model, root):
    text = p.get("prompt", "")
    if p.get("files"):
        source = "\n\n".join((root / f).read_text(encoding="utf-8", errors="replace") for f in p["files"])
        text = source[:p.get("max_chars", len(source))] + "\n\n" + text
    messages = list(p.get("messages") or [{"role": "user", "content": text}])
    if p.get("system"):
        messages.insert(0, {"role": "system", "content": p["system"]})
    body = {"model": model, "messages": messages, "max_tokens": p.get("max_tokens", 256), "temperature": 0, "seed": 1}
    if "thinking" in p:
        body["chat_template_kwargs"] = {"enable_thinking": bool(p["thinking"])}
    if p.get("tools"):
        body["tools"] = p["tools"]
    return body


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--url", default="http://127.0.0.1:8080", help="server address, without /v1")
    parser.add_argument("--control", type=Path, help="the server's control directory (GUFO_RESIDENCY_DIR)")
    parser.add_argument("--prompts", type=Path, default=here / "prompts.json")
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="where the prompts' files are; default: here")
    parser.add_argument("--model", help="default: the first model the server lists")
    parser.add_argument("--seconds", type=float, default=0, help="send no new prompt after this long; 0: no limit")
    args = parser.parse_args()

    prompts = ordered(json.loads(args.prompts.read_text(encoding="utf-8")))
    base = args.url.rstrip("/")
    try:
        model = args.model or request(f"{base}/v1/models", timeout=10)["data"][0]["id"]
        bodies = [body_of(p, model, args.root) for p in prompts]
    except OSError as e:
        sys.exit(f"error: {e}")
    if args.control:
        try:
            set_trace(args.control, True)
        except (OSError, RuntimeError) as e:
            sys.exit(f"error: {e}")

    labels, totals, start = {}, {}, time.monotonic()
    try:
        for p, body in zip(prompts, bodies):
            if args.seconds and time.monotonic() - start > args.seconds:
                print(f"time limit: {len(prompts) - len(labels)} prompts not sent")
                break
            try:
                usage = request(f"{base}/v1/chat/completions", body)["usage"]
            except urllib.error.HTTPError as e:
                sys.exit(f"error: {p['label']}: {e.code} {e.read().decode(errors='replace')[:300]}")
            except OSError as e:
                sys.exit(f"error: {p['label']}: {e}")
            labels[len(labels)] = p["label"]
            t = totals.setdefault(p["label"], [0, 0, 0])
            for i, n in enumerate((1, usage["prompt_tokens"], usage["completion_tokens"])):
                t[i] += n
    finally:
        if args.control:
            set_trace(args.control, False)
            (args.control / "labels.json").write_text(json.dumps(labels, indent=1) + "\n")
    print(f"{'label':>16}{'requests':>10}{'prompt':>9}{'generated':>11}")
    for name, t in list(totals.items()) + [("total", [sum(x) for x in zip(*totals.values())])]:
        print(f"{name:>16}{t[0]:>10}{t[1]:>9}{t[2]:>11}")
    print(f"{time.monotonic() - start:.0f} s")
    if args.control:
        s = status(args.control)
        print(f"trace: {args.control / 'trace.bin'}, {s.get('trace_bytes')} bytes" + (f", error: {s['error']}" if s.get("error") else ""))
        seen = sum(line.startswith("p ") and line.endswith(" 1")
                   for line in (args.control / "trace.bin.passes").read_text().splitlines())
        if seen != len(labels):
            print(f"warning: the trace has {seen} requests, not {len(labels)}: other clients were active, so the labels are wrong")


if __name__ == "__main__":
    main()
