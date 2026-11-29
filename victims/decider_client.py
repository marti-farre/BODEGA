"""BODEGA victim backed by pplx-decider-v1.1-27b, served by acl2027/decider/decider_server.py.

The server runs in its own env (py3.12) in the same SLURM job; DECIDER_PORT gives its port.
Zero-shot decision model: no BODEGA training, prompts chosen on the dev split.
"""
import json
import os
import time
import urllib.request

import numpy as np
import OpenAttack


class VictimDecider(OpenAttack.Classifier):
    def __init__(self, task, port=None, chunk=64):
        self.task = task
        self.url = f"http://127.0.0.1:{port or os.environ['DECIDER_PORT']}"
        self.chunk = chunk

    def _post(self, path, payload):
        data = json.dumps(payload).encode()
        for attempt in range(30):
            try:
                req = urllib.request.Request(self.url + path, data=data,
                                             headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=3600) as r:
                    return json.loads(r.read())
            except OSError:
                if attempt == 29:
                    raise
                time.sleep(10)

    def get_prob(self, input_):
        out = []
        for i in range(0, len(input_), self.chunk):
            out += self._post("/prob", {"task": self.task, "texts": list(input_[i:i + self.chunk])})["probs"]
        return np.array(out)

    def get_pred(self, input_):
        return self.get_prob(input_).argmax(axis=1)

    def finalise(self):
        """attack.py calls this on cached victims; the server keeps its own cache."""
        pass

    def stats(self):
        return self._post("/stats", {})
