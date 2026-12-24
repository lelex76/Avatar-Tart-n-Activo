import numpy as np
import librosa

RATE = 44100

def audio_features(path):
    data, sr = librosa.load(str(path), sr=RATE, mono=True, duration=12.0)
    data = data.astype(np.float32)
    peak = np.max(np.abs(data)) if len(data) else 1
    if peak > 0:
        data /= peak
    if len(data) < 2048:
        data = np.pad(data, (0, 2048 - len(data)))
    frame, hop = 2048, 1024
    windows = np.lib.stride_tricks.sliding_window_view(data, frame)[::hop]
    windows = windows * np.hanning(frame)
    spectrum = np.abs(np.fft.rfft(windows, axis=1))
    freqs = np.fft.rfftfreq(frame, 1 / RATE)
    power = spectrum ** 2
    total = power.sum(axis=1) + 1e-9
    rms = np.sqrt(np.mean(windows ** 2, axis=1))
    centroid = (spectrum * freqs).sum(axis=1) / (spectrum.sum(axis=1) + 1e-9)
    bandwidth = np.sqrt((power * (freqs[None, :] - centroid[:, None]) ** 2).sum(axis=1) / total)
    rolloff_idx = np.argmax(np.cumsum(power, axis=1) >= 0.85 * total[:, None], axis=1)
    rolloff = freqs[rolloff_idx]
    zcr = np.mean(np.signbit(windows[:, 1:]) != np.signbit(windows[:, :-1]), axis=1)
    flatness = np.exp(np.mean(np.log(spectrum + 1e-8), axis=1)) / (np.mean(spectrum, axis=1) + 1e-8)
    bands = []
    limits = np.geomspace(30, RATE / 2, 9)
    for lo, hi in zip(limits[:-1], limits[1:]):
        mask = (freqs >= lo) & (freqs < hi)
        bands.append(np.mean(power[:, mask]) if mask.any() else 0)
    return np.array([
        rms.mean(), rms.std(),
        centroid.mean(), centroid.std(),
        bandwidth.mean(), rolloff.mean(),
        zcr.mean(), flatness.mean(),
        *bands
    ], dtype=np.float64)
