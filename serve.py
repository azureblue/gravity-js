#!/usr/bin/env python3
"""Static server for the gravity pages.

Sends the cross-origin isolation headers that SharedArrayBuffer needs (the CPU
Barnes-Hut page then uses one memory shared by all workers), and disables
caching so edited modules and shaders are always reloaded.

    python3 serve.py [port]      # default 8000
"""
import http.server
import sys


class Handler(http.server.SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header('Cross-Origin-Opener-Policy', 'same-origin')
        self.send_header('Cross-Origin-Embedder-Policy', 'require-corp')
        self.send_header('Cache-Control', 'no-store')
        super().end_headers()


Handler.extensions_map['.wasm'] = 'application/wasm'
Handler.extensions_map['.wgsl'] = 'text/plain'

port = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
print(f'Serving on http://localhost:{port}/ (cross-origin isolated)')
http.server.ThreadingHTTPServer(('', port), Handler).serve_forever()
