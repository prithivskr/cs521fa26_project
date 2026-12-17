"""Stream compiler progress for a bench/run_all.sh run directory.

Usage: python3 bench/watch.py bench/runs/<stamp> [--interval SECONDS] [--once]

Prints every candidate as it is evaluated (proved or not, simulator cycles) and
a status table every interval. Exits when every run's log has finished.
"""
import argparse
import json
import time
from pathlib import Path


def events(path: Path, offset: int):
    try:
        with path.open('rb') as f:
            f.seek(offset)
            data = f.read()
    except FileNotFoundError:
        return [], offset
    end = data.rfind(b'\n') + 1  # only complete lines
    out = []
    for line in data[:end].splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:
            pass
    return out, offset + end


def finished(log: Path):
    try:
        text = log.read_text(errors='replace')
    except FileNotFoundError:
        return None
    for line in reversed(text.splitlines()):
        if line.startswith('PASS:'):
            return 'PASS'
        if line.startswith('FAIL') or line.startswith('error:') or 'Traceback' in line:
            return 'FAIL'
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run', type=Path)
    ap.add_argument('--interval', type=float, default=60.0)
    ap.add_argument('--once', action='store_true', help='print the status table and exit')
    args = ap.parse_args()
    names = sorted(p.name[:-4] for p in args.run.glob('*.log'))
    state = {n: {'offsets': {}, 'submitted': 0, 'proved': 0, 'best': None, 'stop': None} for n in names}
    started = time.monotonic()
    last_table = 0.0
    while True:
        for name in names:
            s = state[name]
            for path in sorted((args.run / f'{name}.work').glob('arms/*/records/events.jsonl')):
                new, s['offsets'][path] = events(path, s['offsets'].get(path, 0))
                arm = path.parts[-3]
                for e in new:
                    kind = e.get('kind')
                    if kind == 'candidate':
                        s['submitted'] += 1
                        cycles = e.get('cycles')
                        if e.get('proved'):
                            s['proved'] += 1
                        if e.get('qualifies') and cycles and (s['best'] is None or cycles < s['best']):
                            s['best'] = cycles
                        if not args.once:
                            line = f"[{time.strftime('%H:%M:%S')}] {name:<22} {arm}/{e.get('id')}: {e.get('status')}"
                            if e.get('proved'):
                                line += '  PROVED'
                            if cycles:
                                line += f'  cycles={cycles}'
                            if s['best']:
                                line += f"  (best {s['best']})"
                            print(line, flush=True)
                    elif kind == 'finish':
                        s['stop'] = e.get('stop_reason') or e.get('error')
        done = {n: finished(args.run / f'{n}.log') for n in names}
        now = time.monotonic()
        if args.once or now - last_table >= args.interval or all(done.values()):
            last_table = now
            print(f"\n{'spec':<24}{'state':<9}{'proved/submitted':<18}{'best cycles':<13}stop"
                  f"   [{(now - started) / 60:.0f} min]")
            for n in names:
                s = state[n]
                ratio = f"{s['proved']}/{s['submitted']}"
                print(f"{n:<24}{done[n] or 'running':<9}{ratio:<18}{s['best'] or '-':<13}{s['stop'] or ''}")
            print(flush=True)
        if args.once or all(done.values()):
            return
        time.sleep(5)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        pass
