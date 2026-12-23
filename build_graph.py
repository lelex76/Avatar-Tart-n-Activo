import os
import numpy as np
import librosa
from sklearn.neighbors import kneighbors_graph
from pyvis.network import Network

BASE = os.path.dirname(os.path.abspath(__file__))
AUDIO_DIR = os.path.join(BASE, "audios")
OUT_HTML = os.path.join(BASE, "graph.html")

files = sorted([f for f in os.listdir(AUDIO_DIR) if f.lower().endswith(".mp3")])
features = []
for f in files:
    y, sr = librosa.load(os.path.join(AUDIO_DIR, f), sr=22050, mono=True)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    features.append(np.mean(mfcc, axis=1))

X = np.array(features)
A = kneighbors_graph(X, n_neighbors=3, mode="distance", include_self=False).toarray()

dists = np.sort(A[A > 0])
if len(dists) > 0:
    i1 = int(len(dists) * 0.33)
    i2 = int(len(dists) * 0.66)
    q1 = dists[min(i1, len(dists)-1)]
    q2 = dists[min(i2, len(dists)-1)]
else:
    q1 = q2 = 1.0

net = Network(height="100vh", width="100%", bgcolor="rgba(0,0,0,0)", font_color="white")
net.set_options("""
{
  "physics": {"enabled": false},
  "nodes": {"font": {"size": 14, "color": "#ffffff", "strokeWidth": 2, "strokeColor": "#000000"}, "shape": "dot"},
  "edges": {"smooth": false},
  "interaction": {"dragNodes": true, "dragView": true, "zoomView": true, "hover": true}
}
""")

for i, f in enumerate(files):
    net.add_node(i, label=f.replace(".mp3", ""), title=f, size=38,
                 shape="circularImage",
                 image="http://localhost:8765/manos.png",
                 borderWidth=3,
                 color={"border": "#f97316", "background": "#1a1a2e"})

for i in range(len(files)):
    for j in range(len(files)):
        if A[i][j] > 0:
            d = A[i][j]
            if d <= q1:
                color = "#ffffff"
            elif d <= q2:
                color = "#ef4444"
            else:
                color = "#3b82f6"
            net.add_edge(i, j, color=color, width=0.7)

html = net.generate_html()

css = """
<style>
body, html { margin: 0; padding: 0; overflow: hidden; background-color: #0e0d0c; }
#mynetwork {
    background-image: linear-gradient(rgba(12,12,16,0.35), rgba(12,12,16,0.35)), url("http://localhost:8765/ok.png");
    background-size: cover;
    background-position: center;
    background-repeat: no-repeat;
}
#nowplaying {
    position: fixed; bottom: 18px; left: 18px;
    background: rgba(10,10,14,0.82); color: #fbbf24;
    font-family: monospace; font-size: 18px;
    padding: 10px 16px; border: 2px solid #f97316;
    border-radius: 10px; letter-spacing: 1px; z-index: 9999; pointer-events: none;
}
</style>
<div id="nowplaying">REPRODUCIENDO: —</div>
"""

js = """
<script>
window.addEventListener("load", function() {
    if (typeof network === "undefined") return;

    setTimeout(function() {
        // Capa invisible para slide fácil + mantener colores de grupo
        var edgesData = network.body.data.edges;
        var originales = edgesData.get();
        var nuevos = [];

        originales.forEach(function(e) {
            var c = (e.color && e.color.color) ? e.color.color : "#ffffff";
            // capa invisible ancha
            nuevos.push({
                id: e.id + "_hit",
                from: e.from, to: e.to,
                color: { color: "#000000", opacity: 0.001 },
                width: 14, smooth: false
            });
            // hilo visible fino
            nuevos.push({
                id: e.id + "_v",
                from: e.from, to: e.to,
                color: { color: c, opacity: 0.95 },
                width: 0.7, smooth: false
            });
        });

        edgesData.clear();
        edgesData.add(nuevos);

        window._currentAudio = null;
        var ultimo = 0;

        function reproducir(idx) {
            if (window._currentAudio) window._currentAudio.pause();
            window._currentAudio = new Audio("http://localhost:8765/audio/" + idx);
            window._currentAudio.play().catch(function(e){ console.error("play error:", e); });
            var label = (idx + 1 < 10 ? "0" : "") + (idx + 1);
            var np = document.getElementById("nowplaying");
            if (np) np.innerText = "REPRODUCIENDO: " + label + ".mp3";
        }

        network.on("click", function(params) {
            if (params.nodes.length > 0) reproducir(params.nodes[0]);
            else if (params.edges.length > 0) {
                var ed = network.body.data.edges.get(params.edges[0]);
                if (ed) reproducir(ed.to);
            }
        });

        network.on("hoverEdge", function(params) {
            var now = Date.now();
            if (now - ultimo < 250) return;
            ultimo = now;
            var ed = network.body.data.edges.get(params.edge);
            if (ed) reproducir(ed.to);
        });
    }, 400);
});
</script>
"""

html = html.replace("</head>", css + "</head>")
html = html.replace("</html>", js + "</html>")

with open(OUT_HTML, "w", encoding="utf-8") as f:
    f.write(html)

print("Grafo completo generado:", OUT_HTML)
