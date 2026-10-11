"""Start the local demo in the background and open it in the default browser."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
import urllib.error
import urllib.request
import webbrowser

HERE = Path(__file__).resolve().parent


def ready(url):
    try:
        with urllib.request.urlopen(url + '/api/config', timeout=2) as response:
            version=json.load(response).get('version','')
            return version=='category-compact-v7' or version.startswith('material-transfer-')
    except (OSError, ValueError):
        return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=7860)
    parser.add_argument('--no-browser', action='store_true')
    args = parser.parse_args()
    url = 'http://127.0.0.1:%d' % args.port
    if not ready(url):
        log = HERE / 'server.log'
        with log.open('ab') as output:
            process = subprocess.Popen([sys.executable, str(HERE / 'server.py'), '--port', str(args.port)],
                                       cwd=HERE.parent, stdin=subprocess.DEVNULL, stdout=output, stderr=output,
                                       creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        for _ in range(30):
            if ready(url):
                break
            if process.poll() is not None:
                raise SystemExit('Could not start demo. See ' + str(log))
            time.sleep(.5)
        else:
            raise SystemExit('Startup timed out. See ' + str(log))
    print('FoodState demo: ' + url)
    if not args.no_browser:
        webbrowser.open(url)


if __name__ == '__main__':
    main()
