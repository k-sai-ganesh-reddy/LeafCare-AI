from collections import deque, Counter
from threading import Lock
from time import monotonic
from math import ceil

lock = Lock()
recent = deque(maxlen=200)
started = monotonic()
totals = Counter()

def record(status, seconds):
    with lock:
        totals['requests'] += 1
        totals['success' if 200 <= status < 300 else 'errors'] += 1
        recent.append((status, seconds))

def snapshot():
    with lock:
        times = sorted(t for s,t in recent if 200 <= s < 300)
        return dict(totals, requests=totals['requests'], success=totals['success'], errors=totals['errors'], sample_count=len(times), average_seconds=round(sum(times)/len(times),3) if times else None, p95_seconds=round(times[ceil(.95*len(times))-1],3) if times else None, uptime_seconds=round(monotonic()-started), scope='Current server process; last 200 requests for latency')
