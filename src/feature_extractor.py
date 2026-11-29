"""Time-domain and STFT log-magnitude feature extraction with strict reference-only standardization."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Tuple

import numpy as np
from scipy.signal import stft


@dataclass
class FeatureBundle:
    """Standardized time-domain and frequency-domain (STFT) representations."""

    time_features: np.ndarray     # shape (N, L * D), float32
    freq_features: np.ndarray     # shape (N, D * n_freqs * n_frames), float32
    history_shape: Tuple[int, int]  # (L, D)
    stft_shape: Tuple[int, int, int]  # (D, n_freqs, n_frames)
    stft_freqs: np.ndarray        # (n_freqs,)
    stft_times: np.ndarray        # (n_frames,)


class TimeFrequencyFeatureExtractor:
    """Extract and reference-standardize flattened time windows and STFT log1p magnitudes.

    Strictly forbids per-window standardization and strictly fits standardization
    statistics on the Reference split only.
    """

    def __init__(self, feature_cfg: Dict[str, Any]):
        stft_cfg = feature_cfg.get("stft", {})
        self.nperseg = int(stft_cfg.get("nperseg", 16))
        self.noverlap = int(stft_cfg.get("noverlap", 8))
        self.window = str(stft_cfg.get("window", "hann"))
        self.feature_type = str(stft_cfg.get("feature", "log1p_magnitude"))
        self.boundary = stft_cfg.get("boundary", "zeros")
        self.padded = bool(stft_cfg.get("padded", True))
        self.std_eps = float(feature_cfg.get("std_eps", 1e-6))

        if self.feature_type != "log1p_magnitude":
            raise ValueError(f"Unsupported STFT feature type: {self.feature_type}")

        self.is_fitted: bool = False
        self.time_mean_: np.ndarray | None = None
        self.time_std_: np.ndarray | None = None
        self.freq_mean_: np.ndarray | None = None
        self.freq_std_: np.ndarray | None = None
        self.history_shape_: Tuple[int, int] | None = None
        self.stft_shape_: Tuple[int, int, int] | None = None
        self.stft_freqs_: np.ndarray | None = None
        self.stft_times_: np.ndarray | None = None

    def _raw_time_features(self, histories: np.ndarray) -> np.ndarray:
        if histories.ndim != 3:
            raise ValueError(f"Expected histories shape (N, L, D), got {histories.shape}")
        return histories.reshape(histories.shape[0], -1).astype(np.float64)

    def _raw_stft_features(
        self, histories: np.ndarray
    ) -> Tuple[np.ndarray, Tuple[int, int, int], np.ndarray, np.ndarray]:
        n_samples, seq_len, n_vars = histories.shape
        per_var_specs = []
        freqs_out = None
        times_out = None
        for d in range(n_vars):
            freqs, times, zxx = stft(
                histories[:, :, d],
                fs=1.0,
                window=self.window,
                nperseg=self.nperseg,
                noverlap=self.noverlap,
                boundary=self.boundary,
                padded=self.padded,
                axis=1,
            )
            mag = np.log1p(np.abs(zxx)).astype(np.float64)  # (N, n_freqs, n_frames)
            per_var_specs.append(mag)
            freqs_out = freqs
            times_out = times

        stacked = np.stack(per_var_specs, axis=1)  # (N, D, n_freqs, n_frames)
        stft_shape = (n_vars, stacked.shape[2], stacked.shape[3])
        return stacked.reshape(n_samples, -1), stft_shape, freqs_out, times_out

    def fit(self, reference_histories: np.ndarray) -> "TimeFrequencyFeatureExtractor":
        """Fit mean and std on Reference split ONLY."""
        raw_time = self._raw_time_features(reference_histories)
        raw_freq, stft_shape, freqs, times = self._raw_stft_features(reference_histories)

        self.time_mean_ = raw_time.mean(axis=0)
        self.time_std_ = np.maximum(raw_time.std(axis=0), self.std_eps)

        self.freq_mean_ = raw_freq.mean(axis=0)
        self.freq_std_ = np.maximum(raw_freq.std(axis=0), self.std_eps)

        self.history_shape_ = (reference_histories.shape[1], reference_histories.shape[2])
        self.stft_shape_ = stft_shape
        self.stft_freqs_ = freqs
        self.stft_times_ = times
        self.is_fitted = True
        return self

    def transform(self, histories: np.ndarray) -> FeatureBundle:
        """Transform histories using fitted Reference statistics."""
        if not self.is_fitted:
            raise RuntimeError("TimeFrequencyFeatureExtractor must be fitted on Reference before transform.")
        if (histories.shape[1], histories.shape[2]) != self.history_shape_:
            raise ValueError(
                f"History shape {(histories.shape[1], histories.shape[2])} != fitted {self.history_shape_}"
            )

        raw_time = self._raw_time_features(histories)
        raw_freq, _, _, _ = self._raw_stft_features(histories)

        norm_time = ((raw_time - self.time_mean_) / self.time_std_).astype(np.float32)
        norm_freq = ((raw_freq - self.freq_mean_) / self.freq_std_).astype(np.float32)

        return FeatureBundle(
            time_features=norm_time,
            freq_features=norm_freq,
            history_shape=self.history_shape_,
            stft_shape=self.stft_shape_,
            stft_freqs=self.stft_freqs_.copy(),
            stft_times=self.stft_times_.copy(),
        )

    def fit_transform(self, reference_histories: np.ndarray) -> FeatureBundle:
        return self.fit(reference_histories).transform(reference_histories)
