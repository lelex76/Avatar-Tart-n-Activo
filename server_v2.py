import os
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler

BASE = os.path.dirname(os.path.abspath(__file__))
AUDIO_DIR = os.path.join(BASE, "audios")
GRAPH_HTML = os.path.join(BASE, "graph_v2.html")
files = sorted([f for f in os.listdir(AUDIO_DIR) if f.lower().endswith(".mp3")])

class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/" or self.path == "/graph_v2.html":
            with open(GRAPH_HTML, "rb") as f:
                content = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)
        elif self.path in ("/ok.png", "/manos.png"):
            path = os.path.join(BASE, self.path.lstrip("/"))
            with open(path, "rb") as f:
                data = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        elif self.path.startswith("/audio/"):
            idx = int(self.path.split("/")[-1])
            path = os.path.join(AUDIO_DIR, files[idx])
            with open(path, "rb") as f:
                data = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "audio/mpeg")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(data)
        else:
            self.send_response(404)
            self.end_headers()

    def log_message(self, *args):
        pass

if __name__ == "__main__":
    print("Servidor V2 en http://localhost:8766")
    ThreadingHTTPServer(("localhost", 8766), Handler).serve_forever()
