import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/provision_ollama.py'
spec = importlib.util.spec_from_file_location('provision_ollama', SCRIPT)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class ProgressTests(unittest.TestCase):
    def test_resume_and_eta(self):
        p = module.Progress(0)
        p.update(dict(status='pulling', digest='a', total=100, completed=40), 10)
        self.assertIn('ETA unavailable', p.line(10))
        p.update(dict(status='pulling', digest='a', total=100, completed=60), 20)
        self.assertIn('layer ETA ~00m 20s', p.line(20))
        self.assertIn('whole-model ETA unknown', p.line(20))
        self.assertIn('no recent byte progress', p.line(35))
        p.update(dict(status='pulling', digest='a', total=100, completed=100), 40)
        self.assertIn('layer complete', p.line(40))
        p.update(dict(status='verifying digest'), 41)
        self.assertNotIn('layer ETA', p.line(41))

    def run_fake(self, mode):
        calls = []
        installed = mode == 'cached'
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args): pass
            def do_POST(self):
                nonlocal installed
                body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                calls.append((self.path,body))
                if self.path == '/api/show':
                    self.send_response(200 if installed else 404)
                    self.end_headers()
                    self.wfile.write(b'{}')
                else:
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(b'{"status":"pulling manifest"}\n')
                    if mode == 'error':
                        self.wfile.write(b'{"error":"network error"}\n')
                    elif mode == 'truncated':
                        pass
                    else:
                        self.wfile.write(b'{"status":"pulling","digest":"abc","total":100,"completed":100}\n{"status":"success"}\n')
                        installed = True
        with ThreadingHTTPServer(('127.0.0.1', 0), Handler) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                result = subprocess.run([sys.executable,str(SCRIPT)], env={**os.environ,'OLLAMA_BASE_URL':f'http://127.0.0.1:{server.server_port}','OLLAMA_MODEL':'test-model'}, capture_output=True,text=True,timeout=15)
            finally:
                server.shutdown()
                thread.join()
        return result,calls

    def test_cached(self):
        result,calls = self.run_fake('cached')
        self.assertEqual(result.returncode,0,result.stdout)
        self.assertEqual(len(calls),1)
        self.assertIn('already installed',result.stdout)

    def test_success(self):
        result,calls = self.run_fake('success')
        self.assertEqual(result.returncode,0,result.stdout)
        self.assertEqual([c[0] for c in calls], ['/api/show','/api/pull','/api/show'])
        self.assertIn('Total setup time',result.stdout)

    def test_error(self):
        result,_ = self.run_fake('error')
        self.assertNotEqual(result.returncode,0)
        self.assertIn('network error',result.stdout)

    def test_truncated_stream(self):
        result,_ = self.run_fake('truncated')
        self.assertNotEqual(result.returncode,0)
        self.assertIn('without a success',result.stdout)

if __name__ == '__main__': unittest.main()
