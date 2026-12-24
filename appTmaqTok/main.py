import time
from pathlib import Path
import numpy as np
import librosa
import pygame

from audio_features import audio_features
from unsupervised import UnsupervisedTopology
from supervised import OnlineSupervised
from reinforcement import ContextualBandit
from state_store import save_state, load_state

AUDIO_DIR = Path("/Users/ricardov/Desktop/kastremix/audios")
RATE = 44100
TEMPERATURE = 0.80  # subido para que se note la mezcla

ACTIONS = [
    (0.55, 1.0),
    (0.75, 1.0),
    (0.95, 1.0),
    (1.10, 1.0),
]

def project(p, w, h):
    x = w * 0.5 + p[0] * w * 0.32
    y = h * 0.5 - p[1] * h * 0.32
    return int(x), int(y)

def main():
    files = sorted(list(AUDIO_DIR.glob("*.wav")) + list(AUDIO_DIR.glob("*.mp3")))
    if not files:
        print("No hay audios en", AUDIO_DIR)
        return

    print(f"Analizando {len(files)} audios...")
    feats = np.array([audio_features(p) for p in files])
    mean = feats.mean(axis=0)
    std = feats.std(axis=0) + 1e-8
    std_feats = (feats - mean) / std
    _, _, vt = np.linalg.svd(std_feats, full_matrices=False)
    latent = std_feats @ vt[:3].T
    latent /= np.maximum(np.max(np.abs(latent), axis=0), 1e-8)

    topo = UnsupervisedTopology(insert_every=5)
    topo.init_from_latent(latent)
    sup = OnlineSupervised(n_features=3, n_classes=len(files))
    bandit = ContextualBandit(n_states=3, n_actions=4)

    saved = load_state("tmaqtok")
    if saved is not None:
        try:
            topo.nodes = [n.copy() for n in saved["nodes"]]
            topo.node_hits = saved["node_hits"].astype(int).tolist()
            topo.learn_count = int(saved["learn_count"])
            sup.W = saved["W"]
            sup.b = saved["b"]
            bandit.Q = saved["Q"]
            bandit.epsilon = float(saved["epsilon"])
            print(f"Estado cargado: nodos={len(topo.nodes)} learn={topo.learn_count}")
        except Exception as e:
            print("No se pudo cargar estado:", e)

    spans = latent.max(axis=0) - latent.min(axis=0) + 1e-8
    steps = 0.35 * spans
    current_target = latent[0].copy()
    current_action = 0
    current_state_idx = 0
    episode_start = time.time()
    touching = False
    rng = np.random.default_rng()

    pygame.mixer.pre_init(RATE, -16, 2, 512)
    pygame.init()
    pygame.mixer.set_num_channels(len(files) + 4)
    channels = []
    sounds = []
    for p in files:
        y, sr = librosa.load(str(p), sr=RATE, mono=True, duration=8.0)
        y = np.clip(y, -1, 1)
        pcm = (y * 32767).astype(np.int16)
        stereo = np.column_stack([pcm, pcm])
        snd = pygame.mixer.Sound(buffer=stereo.tobytes())
        sounds.append(snd)
        ch = pygame.mixer.Channel(len(channels))
        ch.play(snd, loops=-1)
        ch.set_volume(0.0)
        channels.append(ch)

    W, H = 1100, 750
    screen = pygame.display.set_mode((W, H))
    pygame.display.set_caption("TmaqTok — mezcla fluida + aprendizaje")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("menlo", 14)
    big = pygame.font.SysFont("menlo", 18)

    master_gain = 0.60   # arranca audible
    target_gain = 0.60

    running = True
    while running:
        dt = clock.tick(60) / 1000.0
        keys = pygame.key.get_pressed()

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_q:
                    running = False
                elif event.key == pygame.K_r:
                    idx = int(rng.integers(0, len(latent)))
                    current_target = latent[idx].copy()
                elif event.key == pygame.K_SPACE:
                    if not touching:
                        touching = True
                        episode_start = time.time()
                        current_state_idx = int(np.clip(len(topo.edges) % 3, 0, 2))
                        current_action = bandit.choose(current_state_idx)
                        target_gain = ACTIONS[current_action][0]
                    else:
                        touching = False
                        duration = time.time() - episode_start
                        reward = float(np.clip(duration / 3.0, 0.0, 1.0))
                        bandit.update(current_state_idx, current_action, reward)
                        target_gain = 0.30  # baja pero no a 0
                elif event.key in (pygame.K_1, pygame.K_2, pygame.K_3, pygame.K_4):
                    current_action = event.key - pygame.K_1
                elif event.key == pygame.K_l:
                    # etiqueta con el audio más cercano
                    idx = int(np.argmin(np.linalg.norm(latent - current_target, axis=1)))
                    sup.update(current_target, idx, reward=1.0)
                elif event.key == pygame.K_s:
                    save_state("tmaqtok",
                               nodes=np.array(topo.nodes),
                               node_hits=np.array(topo.node_hits),
                               learn_count=topo.learn_count,
                               W=sup.W, b=sup.b,
                               Q=bandit.Q,
                               epsilon=bandit.epsilon)

        moved = False
        if keys[pygame.K_a]:
            current_target[0] -= steps[0] * dt * 4.0
            moved = True
        if keys[pygame.K_d]:
            current_target[0] += steps[0] * dt * 4.0
            moved = True
        if keys[pygame.K_w]:
            current_target[1] += steps[1] * dt * 4.0
            moved = True
        if keys[pygame.K_x]:
            current_target[1] -= steps[1] * dt * 4.0
            moved = True

        dists = np.linalg.norm(latent - current_target[None, :], axis=1)
        weights = np.exp(-(dists ** 2) / (2 * TEMPERATURE ** 2))
        weights /= weights.sum() + 1e-9

        probs = sup.predict_proba(current_target)
        mix = 0.90 * weights + 0.10 * probs
        mix /= mix.sum() + 1e-9

        # normaliza para volumen estable
        mix_norm = mix / (mix.max() + 1e-9)

        master_gain += (target_gain - master_gain) * 0.08

        for i, ch in enumerate(channels):
            ch.set_volume(float(mix_norm[i] * master_gain))

        node = topo.learn(current_target)
        best = int(np.argmax(probs))

        # ---------- dibujo ----------
        screen.fill((8, 14, 22))

        # puntos de audios
        for i, p in enumerate(latent):
            pp = project(p, W, H)
            pygame.draw.circle(screen, (70, 100, 130), pp, 3)

        for (a, b) in topo.edges:
            if a < len(topo.nodes) and b < len(topo.nodes):
                pa = project(topo.nodes[a], W, H)
                pb = project(topo.nodes[b], W, H)
                pygame.draw.line(screen, (30, 70, 90), pa, pb, 1)
        for i, n in enumerate(topo.nodes):
            p = project(n, W, H)
            r = 3 + min(6, topo.node_hits[i] // 4)
            pygame.draw.circle(screen, (70, 170, 190), p, r)
        tp = project(current_target, W, H)
        pygame.draw.circle(screen, (240, 200, 100), tp, 6)
        pygame.draw.circle(screen, (255, 255, 255), tp, 9, 1)

        top_idx = np.argsort(mix_norm)[::-1][:8]
        for k, idx in enumerate(top_idx):
            val = float(mix_norm[idx])
            x0, y0 = 20, 520 + k * 22
            pygame.draw.rect(screen, (30, 50, 70), (x0, y0, 300, 14))
            pygame.draw.rect(screen, (90, 200, 160), (x0, y0, int(300 * val), 14))
            label = font.render(f"{files[idx].name} {val:.2f}", True, (200, 220, 230))
            screen.blit(label, (x0 + 310, y0 - 2))

        hud = [
            f"TmaqTok | nodos={len(topo.nodes)} learn={topo.learn_count}",
            f"nodo_winner={node}  sup->{files[best].name} ({probs[best]:.2f})",
            f"acción={current_action}  estado={current_state_idx}  touching={touching}  gain={master_gain:.2f}",
            f"Q={np.round(bandit.Q, 3).tolist()}  eps={bandit.epsilon:.3f}",
            "",
            "mantén a/d/w/x | SPACE tocar/soltar | r random | 1-4 acción | l etiquetar | s guardar | q salir",
        ]
        for i, line in enumerate(hud):
            surf = font.render(line, True, (180, 210, 220))
            screen.blit(surf, (20, 20 + i * 20))
        pygame.display.flip()

    for ch in channels:
        ch.stop()
    save_state("tmaqtok",
               nodes=np.array(topo.nodes),
               node_hits=np.array(topo.node_hits),
               learn_count=topo.learn_count,
               W=sup.W, b=sup.b,
               Q=bandit.Q,
               epsilon=bandit.epsilon)
    pygame.quit()
    print("Guardado y saliendo.")

if __name__ == "__main__":
    main()
