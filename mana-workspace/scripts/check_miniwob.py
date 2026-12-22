"""Exercise Mana's browser worker against an unmodified local MiniWoB++ checkout.

Usage: python scripts/check_miniwob.py PATH_TO_MINIWOB_REPO --output report.json
The fixed driver sees only Mana observations. The evaluator reads the task's reward.
"""
import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from threading import Thread

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mana.agent.browser_worker import Browser


class QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass


def act(browser, task, observation):
    def target(view, **fields):
        for row in view['elements']:
            if all(row.get(k) == v for k, v in fields.items()):
                return row['ref']
        raise ValueError('Missing actionable element: ' + repr(fields))

    ready = browser.run('click', {'ref': target(observation, text='START')})
    if task == 'click-test':
        label = 'Click Me!'
    else:
        label = re.search(r'"([^"]+)"', ready['text']).group(1)
    if task == 'enter-text':
        ready = browser.run('fill', {'ref': target(ready, tag='input', type='text'), 'text': label})
        if not ready.get('value_verified'):
            raise ValueError('Input value did not round-trip')
        label = 'Submit'
    browser.run('click', {'ref': target(ready, text=label)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkout', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--channel')
    args = parser.parse_args()
    root = args.checkout / 'miniwob/html'
    if not (root / 'core/core.js').is_file():
        parser.error('Expected MiniWoB++ sources under miniwob/html')
    revision = subprocess.check_output(['git', '-C', str(args.checkout), 'rev-parse', 'HEAD'], text=True).strip()
    trials = []
    with tempfile.TemporaryDirectory() as temp, ThreadingHTTPServer(
            ('127.0.0.1', 0), partial(QuietHandler, directory=str(root))) as server:
        url = 'http://127.0.0.1:' + str(server.server_port)
        Thread(target=server.serve_forever, daemon=True).start()
        config = dict(artifacts=str(Path(temp) / 'artifacts'), origins=[url], timeout_seconds=6)
        if args.channel:
            config['channel'] = args.channel
        browser = Browser(config)
        try:
            for task in ('click-test', 'click-button', 'click-link', 'enter-text'):
                for seed in (7, 29, 83):
                    row = dict(task=task, seed=seed, passed=False)
                    try:
                        browser.run('navigate', {'url': url + '/miniwob/' + task + '.html'})
                        browser.page.wait_for_selector('#sync-task-cover')
                        browser.page.evaluate('(s) => { Math.seedrandom(String(s)); }', seed)
                        act(browser, task, browser.run('snapshot', {}))
                        done, reward = browser.page.evaluate('() => [WOB_DONE_GLOBAL, WOB_RAW_REWARD_GLOBAL]')
                        row.update(done=done, raw_reward=reward, passed=done and reward == 1)
                    except Exception as exc:
                        row['error'] = str(exc)[:400]
                    trials.append(row)
        finally:
            browser.close()
            server.shutdown()
    args.output.write_text(json.dumps(dict(revision=revision, driver='fixed', trials=trials), indent=2), encoding='utf-8')
    print(f"{sum(row['passed'] for row in trials)}/{len(trials)} MiniWoB++ episodes passed")
    return int(not all(row['passed'] for row in trials))


if __name__ == '__main__':
    sys.exit(main())
