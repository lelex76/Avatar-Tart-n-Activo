import os
import numpy as np
import librosa
from sklearn.neighbors import kneighbors_graph
from sklearn.cluster import KMeans
from concurrent.futures import ProcessPoolExecutor
from pyvis.network import Network

BASE = os.path.dirname(os.path.abspath(__file__))
AUDIO_DIR = os.path.join(BASE, "audios")
CACHE = os.path.join(BASE, "features.npz")
OUT_HTML = os.path.join(BASE, "graph_v2.html")

def analyze(path):
    y, sr = librosa.load(path, sr=22050, mono=True)
    mfcc = np.mean(librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13), axis=1)
    chroma = np.mean(librosa.feature.chroma_stft(y=y, sr=sr), axis=1)
    rms = float(np.atleast_1d(np.mean(librosa.feature.rms(y=y)))[0])
    tempo = float(np.atleast_1d(librosa.beat.beat_track(y=y, sr=sr)[0])[0])
    return np.concatenate([mfcc, chroma, [rms, tempo]])

def main():
    files = sorted([f for f in os.listdir(AUDIO_DIR) if f.lower().endswith(".mp3")])
    print(f"Encontrados {len(files)} audios.")

    if os.path.exists(CACHE):
        data = np.load(CACHE, allow_pickle=True)
        cached_files = list(data["files"])
        if list(files) == cached_files:
            X = data["X"]
            print("Usando caché de características.")
        else:
            print("Caché desactualizado, reanalizando en paralelo...")
            with ProcessPoolExecutor() as ex:
                feats = list(ex.map(analyze, [os.path.join(AUDIO_DIR, f) for f in files]))
            X = np.array(feats)
            np.savez(CACHE, X=X, files=files)
    else:
        print("Analizando audios en paralelo...")
        with ProcessPoolExecutor() as ex:
            feats = list(ex.map(analyze, [os.path.join(AUDIO_DIR, f) for f in files]))
        X = np.array(feats)
        np.savez(CACHE, X=X, files=files)

    X = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-8)

    n_clusters = min(6, max(2, len(files) // 10)) if len(files) >= 4 else 2
    kmeans = KMeans(n_clusters=n_clusters, n_init="auto", random_state=42).fit(X)
    labels = kmeans.labels_

    n_neighbors = min(4, max(1, len(files) - 1))
    A = kneighbors_graph(X, n_neighbors=n_neighbors, mode="distance", include_self=False).toarray()
    dists = np.sort(A[A > 0])
    q1 = dists[int(len(dists) * 0.33)] if len(dists) else 1
    q2 = dists[int(len(dists) * 0.66)] if len(dists) else 1

    net = Network(height="100vh", width="100%", bgcolor="rgba(0,0,0,0)", font_color="white")
    net.set_options("""{
      "physics": {
        "enabled": true,
        "barnesHut": {"gravitationalConstant": -1800, "springLength": 130},
        "stabilization": {"iterations": 60}
      },
      "nodes": {"font": {"size": 13}, "shape": "dot"},
      "edges": {"smooth": false},
      "interaction": {"dragNodes": true, "dragView": true, "zoomView": true, "hover": true}
    }""")

    colores_cluster = ["#f97316", "#3b82f6", "#ef4444", "#22c55e", "#eab308", "#a855f7"]
    for i, f in enumerate(files):
        net.add_node(i, label=os.path.splitext(f)[0], title=f, size=16,
                     shape="circularImage", image="http://localhost:8766/manos.png",
                     borderWidth=2,
                     color={"border": colores_cluster[labels[i] % len(colores_cluster)], "background": "#1a1a2e"})

    for i in range(len(files)):
        for j in range(len(files)):
            if A[i][j] > 0:
                d = A[i][j]
                c = "#ffffff" if d <= q1 else ("#ef4444" if d <= q2 else "#3b82f6")
                net.add_edge(i, j, color=c, width=0.6)

    html = net.generate_html()

    css = """
<style>
body, html { margin: 0; padding: 0; overflow: hidden; background-color: #0e0d0c; }
#mynetwork {
    background-image: linear-gradient(rgba(12,12,16,0.35), rgba(12,12,16,0.35)), url("http://localhost:8766/ok.png");
    background-size: cover;
    background-position: center;
    background-repeat: no-repeat;
}
#hud {
    position: fixed; top: 14px; left: 14px; z-index: 9999;
    background: rgba(10,10,14,0.82); color: #fbbf24;
    font-family: monospace; font-size: 14px; padding: 8px 12px;
    border: 2px solid #f97316; border-radius: 8px;
}
#hud input, #hud select, #hud button {
    font-family: monospace; font-size: 13px; margin-left: 6px;
    background: #1a1a2e; color: #fff; border: 1px solid #555;
    border-radius: 4px; padding: 3px 6px; cursor: pointer;
}
#nowplaying {
    position: fixed; bottom: 18px; left: 18px;
    background: rgba(10,10,14,0.82); color: #fbbf24;
    font-family: monospace; font-size: 18px;
    padding: 10px 16px; border: 2px solid #f97316;
    border-radius: 10px; letter-spacing: 1px; z-index: 9999; pointer-events: none;
}
#recbtn {
    position: fixed; top: 14px; right: 14px; z-index: 9999;
    background: #dc2626; color: #fff; border: 2px solid #fff;
    font-family: monospace; font-size: 14px; font-weight: bold;
    padding: 8px 14px; border-radius: 8px; cursor: pointer;
}
#recbtn.rec { background: #16a34a; }

#criatura_overlay {
    position: fixed; inset: 0; z-index: 9997; pointer-events: none;
}
#criatura_overlay svg { width: 100%; height: 100%; }
#criatura_pct {
    position: fixed; right: 18px; bottom: 18px; z-index: 9999;
    color: #fbbf24; font-family: monospace; font-size: 14px;
    background: rgba(10,10,14,0.82); padding: 6px 10px;
    border: 1px solid #f97316; border-radius: 6px;
}
body.present #hud, body.present #recbtn, body.present #criatura_pct { display: none; }
</style>
<div id="hud">
  Buscar: <input id="search" placeholder="ej. 07">
  Constelación: <select id="clusterFilter"><option value="-1">Todas</option></select>
  <button id="limpiar">LIMPIAR MEZCLA</button>
</div>
<div id="nowplaying">TARTÁN ACTIVO · ECOCIDIO ES DELITO</div>
<div id="criatura_overlay"><svg id="criatura_svg"></svg></div>
<div id="criatura_pct">PULPO: 0%</div>
<button id="recbtn">● GRABAR</button>
"""

    js = """
<script>
window.addEventListener("load", function() {
    if (typeof network === "undefined") return;

    var voces = [];          // audios sonando (hasta 3)
    var maxVoces = 3;
    var currentIdx = null;
    var partes = [];
    var visitados = new Set();

    var sel = document.getElementById("clusterFilter");
    var seen = {};
    network.body.data.nodes.get().forEach(function(n) {
        var col = n.color && n.color.border ? n.color.border : "#fff";
        if (!seen[col]) {
            seen[col] = true;
            var opt = document.createElement("option");
            opt.value = col; opt.text = col;
            sel.appendChild(opt);
        }
    });

    function activarParte(idx) {
        if (visitados.has(idx)) return;
        visitados.add(idx);
        dibujarTentaculo(idx);
        var total = network.body.data.nodes.get().length;
        var pct = Math.round(visitados.size / total * 100);
        var cp = document.getElementById("criatura_pct");
        if (cp) cp.innerText = "PULPO: " + pct + "%";
    }

    function nodeToScreen(id) {
        var pos = network.getPositions([id])[id];
        var dom = network.canvasToDOM(pos);
        return { x: dom.x, y: dom.y };
    }

    function dibujarTentaculo(idx) {
        var svg = document.getElementById("criatura_svg");
        if (!svg) return;
        var destino = nodeToScreen(idx);
        var centroX = window.innerWidth / 2;
        var centroY = window.innerHeight / 2;
        var c1x = centroX + (destino.x - centroX) * 0.3 + Math.random() * 120 - 60;
        var c1y = centroY + (destino.y - centroY) * 0.3 + Math.random() * 120 - 60;
        var c2x = centroX + (destino.x - centroX) * 0.7 + Math.random() * 120 - 60;
        var c2y = centroY + (destino.y - centroY) * 0.7 + Math.random() * 120 - 60;
        var path = document.createElementNS("http://www.w3.org/2000/svg", "path");
        var d = `M ${centroX} ${centroY} C ${c1x} ${c1y}, ${c2x} ${c2y}, ${destino.x} ${destino.y}`;
        path.setAttribute("d", d);
        path.setAttribute("fill", "none");
        var nodo = network.body.data.nodes.get(idx);
        var colorNodo = (nodo && nodo.color && nodo.color.border) ? nodo.color.border : "#fbbf24";
        path.setAttribute("stroke", colorNodo);
        path.setAttribute("stroke-width", "3");
        path.setAttribute("stroke-linecap", "round");
        path.setAttribute("opacity", "0.75");
        var len = path.getTotalLength ? 1000 : 1000;
        path.style.strokeDasharray = len;
        path.style.strokeDashoffset = len;
        svg.appendChild(path);
        var t0 = performance.now();
        function anim(now) {
            var p = Math.min((now - t0) / 800, 1);
            path.style.strokeDashoffset = len * (1 - p);
            if (p < 1) requestAnimationFrame(anim);
        }
        requestAnimationFrame(anim);

        var brote = document.createElementNS("http://www.w3.org/2000/svg", "circle");
        brote.setAttribute("cx", destino.x);
        brote.setAttribute("cy", destino.y);
        brote.setAttribute("r", 6);
        brote.setAttribute("fill", "#fbbf24");
        brote.setAttribute("opacity", "0.9");
        svg.appendChild(brote);
    }

    function playNode(idx, mezclar) {
        currentIdx = idx;
        var label = (idx + 1 < 10 ? "0" : "") + (idx + 1);
        var np = document.getElementById("nowplaying");
        if (np) np.innerText = "TARTÁN ACTIVO · ECOCIDIO ES DELITO · " + label;

        var a = new Audio("http://localhost:8766/audio/" + idx);
        a.volume = 0;
        a.loop = false;
        a.play().then(function(){
            var t0 = performance.now(), dur = 250;
            function fade(now){
                var p = Math.min((now - t0)/dur, 1);
                a.volume = (mezclar ? 0.45 : 0.72) * p;
                if (p < 1) requestAnimationFrame(fade);
            }
            requestAnimationFrame(fade);
        }).catch(function(e){ console.error("play error:", e); });

        voces.push(a);
        activarParte(idx);

        // Si hay más de maxVoces, bajar y detener la más antigua
        if (voces.length > maxVoces) {
            var viejo = voces.shift();
            try { viejo.pause(); } catch(e){}
        }
    }

    network.on("click", function(params) {
        if (params.nodes.length > 0) {
            playNode(params.nodes[0], true);
        }
    });

    network.on("selectEdge", function(params) {
        if (params.edges.length > 0) {
            var ed = network.body.data.edges.get(params.edges[0]);
            if (ed) playNode(ed.to, true);
        }
    });

    document.getElementById("search").addEventListener("input", function(e) {
        var q = e.target.value.trim().toLowerCase();
        if (!q) return;
        var found = network.body.data.nodes.get().find(function(n) {
            return String(n.label).toLowerCase().includes(q);
        });
        if (found) network.focus(found.id, { scale: 1.6, animation: { duration: 400 } });
    });

    sel.addEventListener("change", function(e) {
        var c = e.target.value;
        var updates = network.body.data.nodes.get().map(function(n) {
            var col = n.color && n.color.border ? n.color.border : "#fff";
            return { id: n.id, hidden: !(c === "-1" || col === c) };
        });
        network.body.data.nodes.update(updates);
    });

    document.getElementById("limpiar").addEventListener("click", function() {
        voces.forEach(function(a){ try { a.pause(); } catch(e){} });
        voces = [];
        currentIdx = null;
        document.getElementById("nowplaying").innerText = "TARTÁN ACTIVO · ECOCIDIO ES DELITO";
    });

    var rec = null, chunks = [];
    document.getElementById("recbtn").addEventListener("click", async function() {
        var btn = this;
        if (rec && rec.state === "recording") { rec.stop(); return; }
        try {
            var stream = await navigator.mediaDevices.getDisplayMedia({
                video: { frameRate: 30 }, audio: true, preferCurrentTab: true
            });
            if (stream.getAudioTracks().length === 0) {
                alert("Activa 'Compartir audio de la pestaña' al grabar.");
                stream.getTracks().forEach(function(t){ t.stop(); });
                return;
            }
            chunks = [];
            rec = new MediaRecorder(stream, { mimeType: "video/webm;codecs=vp9,opus" });
            rec.ondataavailable = function(e){ if (e.data.size > 0) chunks.push(e.data); };
            rec.onstop = function() {
                var blob = new Blob(chunks, { type: "video/webm" });
                var a = document.createElement("a");
                a.href = URL.createObjectURL(blob);
                a.download = "tartan_v2.webm";
                a.click();
                stream.getTracks().forEach(function(t){ t.stop(); });
                btn.innerText = "● GRABAR";
                btn.classList.remove("rec");
            };
            rec.start(1000);
            btn.innerText = "■ DETENER";
            btn.classList.add("rec");
        } catch (err) { alert("Error: " + err.message); }
    });

    window.addEventListener("keydown", function(e) {
        if (e.key === "p" || e.key === "P") document.body.classList.toggle("present");
    });
});
</script>
"""

    html = html.replace("</head>", css + "</head>")
    html = html.replace("</html>", js + "</html>")

    with open(OUT_HTML, "w", encoding="utf-8") as f:
        f.write(html)

    print("Grafo V2 con criatura y mezcla generado:", OUT_HTML)

if __name__ == "__main__":
    main()
