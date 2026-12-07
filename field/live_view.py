"""Open an updated viewer against an already running wave simulation."""
import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-port', type=int, default=8765)
    parser.add_argument('--port', type=int, default=8767)
    parser.add_argument('--checkpoint', type=Path, default=Path('results/wave_live/latest.json'))
    args = parser.parse_args()

    class View(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == '/':
                body = Path(__file__).with_name('live_development.html').read_bytes()
                kind = 'text/html; charset=utf-8'
                status = 200
            elif self.path == '/state.json':
                kind = 'application/json'
                try:
                    with urlopen(f'http://127.0.0.1:{args.source_port}/state.json', timeout=1.5) as source:
                        body = source.read()
                    status = 200
                except (URLError, TimeoutError):
                    try:
                        checkpoint = json.loads(args.checkpoint.read_text())
                        def frame(run):
                            world = dict(run['field'])
                            world['metrics'] = run['history'][-1]
                            return world
                        field, control = checkpoint['field'], checkpoint['control']
                        offline = dict(field=frame(field), control=frame(control),
                                       history=field['history'], control_history=control['history'],
                                       width=len(field['field']['utility']), offline=True)
                        body, status = json.dumps(offline).encode(), 200
                    except (OSError, ValueError, KeyError, IndexError):
                        body, status = b'{"waiting":true}', 503
            else:
                self.send_error(404)
                return
            self.send_response(status)
            self.send_header('Content-Type', kind)
            self.send_header('Cache-Control', 'no-store')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(('127.0.0.1', args.port), View) as server:
        print(f'http://127.0.0.1:{server.server_port}/', flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == '__main__':
    main()
