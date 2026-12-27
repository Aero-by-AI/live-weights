"""Client of the test engine with the state tap (GUFO_TAP_DIR). Part of qwen4_tools/engine.py: only what reading a state needs.

A request to the tap is a control file with a new `seq`. The engine reports the seq it ran in `status` and in the header of the
capture, so "asked for" is never taken for "executed".
"""
import json
import os
import struct
import time
import urllib.request
from pathlib import Path

import numpy as np

HEADER = struct.Struct("<8sIIQQQqIIIIiIIIIiIIfI")           # StateTap::FileHeader
FIELDS = ("magic version header_bytes seq pass_ session position phase run row rows token layers "
          "hc_dim hc_count applied layer op streams alpha reserved").split()
assert HEADER.size == 104 and len(FIELDS) == 21


class Refused(Exception):
    """The engine did not do what was asked."""


class Engine:
    def __init__(self, tap, url="http://127.0.0.1:8206", model="ensaio", post=None, rest=0.25):
        self.tap, self.url, self.model, self.rest = Path(tap), url, model, rest
        self.seq = int(self.status().get("seq") or 0)
        self._post = post or self._http

    def _http(self, path, body):
        req = urllib.request.Request(self.url + path, json.dumps(body).encode(), {"content-type": "application/json"})
        return json.load(urllib.request.urlopen(req, timeout=300))

    def status(self):
        f = self.tap / "status"
        text = f.read_text() if f.exists() else ""
        return dict(line.partition(" ")[::2] for line in text.splitlines())

    def control(self, **keys):
        """Writes a control and returns its generation. `op off` disarms."""
        self.seq += 1
        tmp = self.tap / "control.tmp"
        tmp.write_text("seq %d\n" % self.seq + "".join("%s %s\n" % x for x in keys.items()), newline="\n")
        os.replace(tmp, self.tap / "control")
        return self.seq

    def frame(self, question):
        """The exact text of a direct request, reasoning off."""
        return self._post("/apply-template", {"messages": [{"role": "user", "content": question}], "reasoning_effort": "none",
                                               "chat_template_kwargs": {"enable_thinking": False}})["prompt"]

    def ask(self, prompt, tokens=1):
        """{"text", "tokens"}; greedy."""
        time.sleep(self.rest)
        c = self._post("/v1/completions", {"model": self.model, "prompt": prompt, "max_tokens": tokens, "temperature": 0, "seed": 1,
                                           "presence_penalty": 0, "frequency_penalty": 0, "cache_prompt": False, "logprobs": 20})["choices"][0]
        return {"text": c.get("text", ""), "tokens": (c.get("logprobs") or {}).get("tokens") or []}

    def executed(self, generation, before):
        """Status after a request: raises unless the engine ran `generation` and reports no error."""
        s = self.status()
        if s.get("error"):
            raise Refused(s["error"])
        if int(s.get("seq") or -1) != generation:
            raise Refused("the engine ran generation %s, not %d" % (s.get("seq"), generation))
        if int(s.get("passes_matched", 0)) < 1:              # the engine counts these from zero at every control
            raise Refused("the engine matched no pass of this control")
        return s

    def state(self, prompt, generation=None):
        """(header, [layers, hc_dim]) of the last captured pass; with `generation`, it must be that one."""
        data = (self.tap / "capture.bin").read_bytes() if (self.tap / "capture.bin").exists() else b""
        if len(data) < HEADER.size:
            raise Refused("no capture")
        h = dict(zip(FIELDS, HEADER.unpack_from(data)))
        if generation is not None and h["seq"] != generation:
            raise Refused("the capture is of generation %d, not %d" % (h["seq"], generation))
        a = np.frombuffer(data, np.float32, (h["layers"] + 1) * h["hc_dim"], HEADER.size)
        return h, a.reshape(h["layers"] + 1, h["hc_dim"])[:-1].copy()
