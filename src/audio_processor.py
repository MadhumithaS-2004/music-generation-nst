"""
Audio Preprocessing Pipeline
=============================
Converts raw audio ↔ mel-spectrograms for the NST model.
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Optional, Tuple


# ─────────────────────────────────────────────
#  Config
# ─────────────────────────────────────────────

@dataclass
class AudioConfig:
    sample_rate:   int   = 22050
    n_fft:         int   = 2048          # FFT window size
    hop_length:    int   = 512           # frames between STFT columns
    n_mels:        int   = 128           # mel filter banks
    f_min:         float = 20.0          # Hz
    f_max:         float = 8000.0        # Hz
    duration:      float = 10.0          # seconds to trim/pad to
    top_db:        float = 80.0          # dynamic range for log-mel
    ref_level_db:  float = 20.0


# ─────────────────────────────────────────────
#  Pure-NumPy helpers (no librosa dependency)
# ─────────────────────────────────────────────

def hz_to_mel(hz: float) -> float:
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def mel_to_hz(mel: float) -> float:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def mel_filterbank(
    n_mels: int,
    n_fft:  int,
    sr:     int,
    f_min:  float,
    f_max:  float,
) -> np.ndarray:
    """
    Build a (n_mels, 1 + n_fft//2) mel filterbank matrix.
    """
    mel_min  = hz_to_mel(f_min)
    mel_max  = hz_to_mel(f_max)
    mel_pts  = np.linspace(mel_min, mel_max, n_mels + 2)
    hz_pts   = np.array([mel_to_hz(m) for m in mel_pts])
    bin_pts  = np.floor((n_fft + 1) * hz_pts / sr).astype(int)

    n_freqs  = 1 + n_fft // 2
    fb       = np.zeros((n_mels, n_freqs))
    for m in range(1, n_mels + 1):
        lo, center, hi = bin_pts[m - 1], bin_pts[m], bin_pts[m + 1]
        for k in range(lo, center):
            if center != lo:
                fb[m - 1, k] = (k - lo) / (center - lo)
        for k in range(center, hi):
            if hi != center:
                fb[m - 1, k] = (hi - k) / (hi - center)
    return fb


def stft(audio: np.ndarray, n_fft: int, hop_length: int) -> np.ndarray:
    """Short-time Fourier transform → complex spectrogram."""
    window = np.hanning(n_fft)
    n_frames = 1 + (len(audio) - n_fft) // hop_length
    frames = np.stack([
        audio[i * hop_length : i * hop_length + n_fft] * window
        for i in range(n_frames)
    ])
    return np.fft.rfft(frames, n=n_fft).T   # (1 + n_fft//2, n_frames)


def amplitude_to_db(S: np.ndarray, ref: float = 1.0, top_db: float = 80.0) -> np.ndarray:
    log_spec = 20.0 * np.log10(np.maximum(S, 1e-10)) - 20.0 * np.log10(max(ref, 1e-10))
    log_spec = np.maximum(log_spec, log_spec.max() - top_db)
    return log_spec


def db_to_amplitude(D: np.ndarray, ref: float = 1.0) -> np.ndarray:
    return ref * 10.0 ** (D / 20.0)


# ─────────────────────────────────────────────
#  AudioProcessor
# ─────────────────────────────────────────────

class AudioProcessor:
    """
    Converts raw waveforms to normalised mel-spectrograms and back.

    Methods:
        waveform_to_melspec(audio)  → normalised mel-spectrogram (H, W)
        melspec_to_waveform(spec)   → audio waveform via Griffin-Lim
        load_audio(path)            → np.ndarray
        save_audio(path, audio)
    """

    def __init__(self, config: Optional[AudioConfig] = None):
        self.cfg = config or AudioConfig()
        self._fb = mel_filterbank(
            self.cfg.n_mels, self.cfg.n_fft,
            self.cfg.sample_rate, self.cfg.f_min, self.cfg.f_max,
        )

    # ── waveform → mel ───────────────────────

    def waveform_to_melspec(self, audio: np.ndarray) -> np.ndarray:
        """
        Pipeline:
          1. Trim / pad to fixed duration
          2. STFT → magnitude spectrogram
          3. Mel filterbank projection
          4. Log-scale (dB)
          5. Normalise to [-1, 1]
        """
        audio  = self._pad_or_trim(audio)
        S      = np.abs(stft(audio, self.cfg.n_fft, self.cfg.hop_length))
        mel_S  = np.dot(self._fb, S)                          # (n_mels, T)
        mel_db = amplitude_to_db(mel_S, top_db=self.cfg.top_db)
        return self._normalise(mel_db)

    def _pad_or_trim(self, audio: np.ndarray) -> np.ndarray:
        target = int(self.cfg.sample_rate * self.cfg.duration)
        if len(audio) >= target:
            return audio[:target]
        return np.pad(audio, (0, target - len(audio)))

    @staticmethod
    def _normalise(spec: np.ndarray) -> np.ndarray:
        lo, hi = spec.min(), spec.max()
        if hi - lo < 1e-8:
            return spec
        return 2.0 * (spec - lo) / (hi - lo) - 1.0

    # ── mel → waveform (Griffin-Lim) ─────────

    def melspec_to_waveform(self, spec: np.ndarray, n_iter: int = 60) -> np.ndarray:
        """
        Invert a mel-spectrogram to audio using the Griffin-Lim algorithm.
        """
        # Denormalise
        spec_db    = (spec + 1.0) / 2.0 * self.cfg.top_db - self.cfg.top_db
        mel_power  = db_to_amplitude(spec_db)

        # Pseudo-invert mel filterbank
        mel_power  = np.maximum(mel_power, 1e-10)
        lin_power  = np.dot(self._fb.T, mel_power)            # (1+n_fft//2, T)
        lin_power  = np.maximum(lin_power, 1e-10)

        return self._griffin_lim(lin_power, n_iter)

    def _griffin_lim(self, magnitude: np.ndarray, n_iter: int) -> np.ndarray:
        """Griffin-Lim phase reconstruction."""
        phase  = np.exp(1j * 2 * np.pi * np.random.rand(*magnitude.shape))
        for _ in range(n_iter):
            complex_spec = magnitude * phase
            # iSTFT
            audio  = self._istft(complex_spec)
            # re-STFT
            S_new  = stft(audio, self.cfg.n_fft, self.cfg.hop_length)
            phase  = np.exp(1j * np.angle(S_new))
        return audio

    def _istft(self, complex_spec: np.ndarray) -> np.ndarray:
        window     = np.hanning(self.cfg.n_fft)
        n_frames   = complex_spec.shape[1]
        audio_len  = self.cfg.n_fft + (n_frames - 1) * self.cfg.hop_length
        audio      = np.zeros(audio_len)
        window_sum = np.zeros(audio_len)

        for i in range(n_frames):
            frame   = np.fft.irfft(complex_spec[:, i], n=self.cfg.n_fft)
            start   = i * self.cfg.hop_length
            audio[start : start + self.cfg.n_fft]      += frame * window
            window_sum[start : start + self.cfg.n_fft] += window ** 2

        window_sum = np.maximum(window_sum, 1e-8)
        return audio / window_sum

    # ── I/O (requires scipy) ─────────────────

    def load_audio(self, path: str) -> np.ndarray:
        try:
            from scipy.io import wavfile
            sr, audio = wavfile.read(path)
            if audio.ndim > 1:
                audio = audio.mean(axis=1)
            audio = audio.astype(np.float32)
            # Resample naively if needed (proper resampling requires librosa/resampy)
            if sr != self.cfg.sample_rate:
                factor = self.cfg.sample_rate / sr
                new_len = int(len(audio) * factor)
                audio = np.interp(
                    np.linspace(0, len(audio) - 1, new_len),
                    np.arange(len(audio)), audio
                )
            return audio / (np.abs(audio).max() + 1e-8)
        except ImportError:
            raise ImportError("scipy is required for audio I/O: pip install scipy")

    def save_audio(self, path: str, audio: np.ndarray):
        try:
            from scipy.io import wavfile
            audio_int = (audio * 32767).clip(-32768, 32767).astype(np.int16)
            wavfile.write(path, self.cfg.sample_rate, audio_int)
            print(f"Saved: {path}")
        except ImportError:
            raise ImportError("scipy is required for audio I/O: pip install scipy")
