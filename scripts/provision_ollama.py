"""Stream Ollama pull progress as readable Docker logs; standard library only."""
import json
import os
import queue
import threading
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def duration(seconds):
    seconds = max(0, int(seconds))
    h, rest = divmod(seconds, 3600)
    m, s = divmod(rest, 60)
    return f'{h}h {m:02d}m {s:02d}s' if h else f'{m:02d}m {s:02d}s'


class Progress:
    def __init__(self, start):
        self.start = start
        self.status = 'waiting for Ollama response'
        self.layers = {}
        self.active = None

    def update(self, event, now):
        self.status = event.get('status', self.status)
        digest = event.get('digest')
        total, done = event.get('total'), event.get('completed', 0)
        if digest and isinstance(total, int) and total > 0 and isinstance(done, int):
            done = max(0, min(done, total))
            old = self.layers.get(digest)
            if old is None or done < old[1] or total != old[0]:
                old = (total, done, done, now, now)
            # Keep the first observed offset: resumed/cached bytes do not count as new transfer.
            self.layers[digest] = (total, done, old[2], old[3], now if done > old[1] else old[4])
            self.active = digest
        else:
            self.active = None

    def line(self, now):
        text = f'[{duration(now-self.start)} elapsed] {self.status}'
        if self.active is not None:
            total, done, initial, first, last = self.layers[self.active]
            text += f' | layer {done/total:.1%} ({done/1048576:.1f}/{total/1048576:.1f} MiB)'
            if done == total:
                text += ' | layer complete'
            elif last > first and done > initial and now-last < 15:
                rate = (done-initial)/(last-first)
                text += f' | {rate/1048576:.2f} MiB/s | layer ETA ~{duration((total-done)/rate)}'
            else:
                text += ' | layer ETA unavailable (waiting for transfer samples)' if now-last < 15 else ' | no recent byte progress; ETA unavailable'
        return text + ' | whole-model ETA unknown'


def request(base, path, payload, timeout):
    return urlopen(Request(base+path, data=json.dumps(payload).encode(),
                           headers={'Content-Type':'application/json'}), timeout=timeout)


def stream_pull(base, model, events):
    try:
        with request(base, '/api/pull', {'model':model, 'stream':True}, 300) as response:
            for raw in response:
                if raw.strip():
                    events.put(('event', json.loads(raw)))
        events.put(('end', None))
    except Exception as exc:
        events.put(('error', str(exc)))


def main():
    base = os.environ.get('OLLAMA_BASE_URL', 'http://ollama:11434').rstrip('/')
    model = os.environ.get('OLLAMA_MODEL', 'llama3.1')
    start = time.monotonic()
    print(f'Checking model {model} at {base}', flush=True)
    try:
        with request(base, '/api/show', {'model':model}, 30):
            print(f'Model already installed. Ready in {duration(time.monotonic()-start)}.', flush=True)
            return 0
    except HTTPError as exc:
        if exc.code != 404:
            print(f'Model check failed: {exc}', flush=True)
            return 1
    except Exception as exc:
        print(f'Model check failed: {exc}', flush=True)
        return 1
    print('Model missing; downloading. ETA is per layer, not the entire model.', flush=True)
    events = queue.Queue(maxsize=128)
    threading.Thread(target=stream_pull, args=(base, model, events), daemon=True).start()
    progress = Progress(start)
    last_log = -float('inf')
    success = False
    while True:
        try:
            kind, value = events.get(timeout=1)
        except queue.Empty:
            kind, value = 'tick', None
        now = time.monotonic()
        if kind == 'error':
            print(f'Pull failed: {value}', flush=True)
            return 1
        if kind == 'end':
            if not success:
                print('Pull ended without a success response.', flush=True)
                return 1
            break
        changed = False
        if kind == 'event':
            if value.get('error'):
                print(f'Pull failed: {value["error"]}', flush=True)
                return 1
            prior = (progress.status, progress.active)
            progress.update(value, now)
            changed = prior != (progress.status, progress.active)
            success = success or value.get('status') == 'success'
        if changed or now-last_log >= 5:
            print(progress.line(now), flush=True)
            last_log = now
    try:
        with request(base, '/api/show', {'model':model}, 30):
            pass
    except Exception as exc:
        print(f'Post-download verification failed: {exc}', flush=True)
        return 1
    print(f'Model {model} ready. Total setup time: {duration(time.monotonic()-start)}.', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
