"""Resumable Google API generation; no secret is saved in research artifacts."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError
from zoneinfo import ZoneInfo
import argparse
import ast
import hashlib
import json
import os
import random
import re
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'evidence/gemma_architecture_followup'
LOCK = threading.Lock()
PACIFIC = ZoneInfo('America/Los_Angeles')
ENDPOINT = 'https://generativelanguage.googleapis.com/v1beta/models/'


def credential():
    key = os.environ.get('GOOGLE_API_KEY') or os.environ.get('GEMINI_API_KEY')
    if not key:
        raise RuntimeError('Set GOOGLE_API_KEY or GEMINI_API_KEY to run explicitly requested inference')
    return key


def extract(raw):
    for pattern in [r'```python\s*\n(.*?)```', r'```py\s*\n(.*?)```', r'```\s*\n(.*?)```']:
        matches = re.findall(pattern, raw, re.DOTALL | re.IGNORECASE)
        if matches: return max(matches, key=len).strip()
    return raw.strip()


def append(path, value):
    with LOCK, path.open('a') as stream:
        stream.write(json.dumps(value, ensure_ascii=False) + '\n')
        stream.flush()


def load_done(model):
    p = OUT / f'{model}.generations.jsonl'
    if not p.exists(): return {}
    return {(r['dataset'], r['condition'], r['row_index'], r['completion_index']): r
            for line in p.open() if (r := json.loads(line))}


class Runner:
    def __init__(self, model, key, config, jobs, limit):
        self.model, self.key, self.config = model, key, config
        self.done = load_done(model)
        self.jobs = [(p, ci) for p, ci in jobs if (p['dataset'], p['condition'], p['row_index'], ci) not in self.done]
        if limit: self.jobs = self.jobs[:limit]
        self.mutex = threading.Lock()
        self.next_request = 0
        self.pause_until = 0
        self.phase = 'running'
        self.target = len(jobs)
        self.errors = 0
        self.stop = threading.Event()

    def status(self):
        with self.mutex:
            value = {'model': self.model, 'state': self.phase, 'completed': len(self.done),
                     'planned': self.target, 'request_errors': self.errors,
                     'counts': dict(Counter(r['dataset'] + ' / ' + r['condition'] for r in self.done.values())),
                     'pid': os.getpid()}
            tmp = OUT / f'{self.model}.status.tmp'
            tmp.write_text(json.dumps(value, indent=2) + '\n')
            tmp.replace(OUT / f'{self.model}.status.json')

    def throttle(self):
        while not self.stop.is_set():
            with self.mutex:
                delay = max(self.next_request, self.pause_until) - time.monotonic()
                if delay <= 0:
                    self.next_request = time.monotonic() + 3.1  # <=20 requests/min/model
                    return True
            self.stop.wait(min(max(delay, .1), 30))
        return False

    def generate(self, prompt, ci):
        ident = {k: prompt[k] for k in ['dataset', 'condition', 'row_index', 'problem_id', 'prompt_sha256']}
        ident.update(model=self.model, completion_index=ci)
        body = {'contents': [{'role': 'user', 'parts': [{'text': prompt['prompt']}]}],
                'generationConfig': {'temperature': self.config['temperature'],
                                     'maxOutputTokens': self.config['max_output_tokens'],
                                     'thinkingConfig': {'thinkingLevel': self.config['thinking_level']}}}
        for attempt in range(1, 31):
            if not self.throttle(): return
            started = time.time()
            request = Request(ENDPOINT + self.model + ':generateContent',
                              data=json.dumps(body).encode(),
                              headers={'Content-Type': 'application/json', 'x-goog-api-key': self.key})
            try:
                with urlopen(request, timeout=180) as response:
                    payload = json.load(response)
            except (HTTPError, URLError, TimeoutError) as exc:
                code = getattr(exc, 'code', None)
                text = exc.read().decode(errors='replace') if isinstance(exc, HTTPError) else str(exc)
                text = text.replace(self.key, '[REDACTED]')
                append(OUT / 'request_errors.jsonl', dict(ident, attempt=attempt, http_status=code, error=text))
                with self.mutex: self.errors += 1
                if code in (400, 401, 403, 404):
                    self.phase = 'blocked: API request rejected; see request_errors.jsonl'
                    self.stop.set(); self.status()
                    return
                daily = code == 429 and any(s in text.lower() for s in ['perday', 'per_day', 'per day', 'requestsperday'])
                if daily:
                    now = datetime.now(PACIFIC)
                    reset = (now + timedelta(days=1)).replace(hour=0, minute=2, second=0, microsecond=0)
                    delay = (reset - now).total_seconds()
                    self.phase = 'waiting for daily API quota reset'
                else:
                    delay = min(180, 10 * 2 ** min(attempt, 4))
                    self.phase = 'waiting after API rate limit or service error'
                with self.mutex: self.pause_until = max(self.pause_until, time.monotonic() + delay)
                self.status()
                continue
            candidates = payload.get('candidates', [])
            candidate = candidates[0] if candidates else {}
            parts = candidate.get('content', {}).get('parts', [])
            raw = ''.join(p.get('text', '') for p in parts if not p.get('thought'))
            code = extract(raw)
            try:
                ast.parse(code)
                syntax = 'valid' if code.strip() else 'empty'
            except (SyntaxError, ValueError, TypeError): syntax = 'invalid'
            record = dict(ident, prompt_used=prompt['prompt'], temperature=self.config['temperature'],
                          n_generations=self.config['completions_per_task_condition_model'],
                          max_output_tokens=self.config['max_output_tokens'], thinking_level=self.config['thinking_level'],
                          generated_solution=code, raw_llm_output=raw, syntax=syntax,
                          finish_reason=candidate.get('finishReason'), latency_s=time.time()-started,
                          request_attempt=attempt, usage_metadata=payload.get('usageMetadata'),
                          response_model_version=payload.get('modelVersion'), response=payload)
            append(OUT / f'{self.model}.generations.jsonl', record)
            with self.mutex:
                self.done[(prompt['dataset'], prompt['condition'], prompt['row_index'], ci)] = record
                self.phase = 'running'
            self.status()
            return
        self.phase = 'blocked: retry limit reached; resume to retry unsaved requests'
        self.stop.set(); self.status()

    def run(self):
        self.status()
        # Submit only two requests ahead, so stopping a model does not queue a full experiment.
        with ThreadPoolExecutor(max_workers=2) as pool:
            iterator = iter(self.jobs)
            pending = set()
            for _ in range(2):
                job = next(iterator, None)
                if job: pending.add(pool.submit(self.generate, *job))
            while pending:
                future = next(as_completed(pending)); pending.remove(future)
                future.result()
                job = next(iterator, None) if not self.stop.is_set() else None
                if job: pending.add(pool.submit(self.generate, *job))
        if not self.stop.is_set(): self.phase = 'complete' if len(self.done) == self.target else 'limited run complete; ready to resume'
        self.status()
        print(self.model, self.phase, len(self.done), '/', self.target, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--models', nargs='+', required=True)
    parser.add_argument('--limit', type=int, default=0)
    args = parser.parse_args()
    config = json.loads((OUT / 'design.json').read_text())
    path = OUT / 'prompts_and_oracles.jsonl'
    assert hashlib.sha256(path.read_bytes()).hexdigest() == config['payload_sha256']
    assert set(args.models) <= set(config['models'])
    prompts = [json.loads(line) for line in path.open()]
    random.Random(4242).shuffle(prompts)
    jobs = [(p, ci) for ci in range(config['completions_per_task_condition_model']) for p in prompts]
    key = credential()
    with ThreadPoolExecutor(max_workers=len(args.models)) as pool:
        futures = [pool.submit(Runner(m, key, config, jobs, args.limit).run) for m in args.models]
        for future in futures: future.result()


if __name__ == '__main__': main()
