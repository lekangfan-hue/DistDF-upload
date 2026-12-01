"""Feature extraction wrapper reusing MVP-1 TimeFrequencyFeatureExtractor without modification."""

from __future__ import annotations

from typing import Any, Dict

import numpy as np

from src.feature_extractor import FeatureBundle, TimeFrequencyFeatureExtractor


class MVP11FeatureExtractor:
    """Thin wrapper around MVP-1 TimeFrequencyFeatureExtractor with weight-analysis helpers.

    Strictly fits standardization statistics on training-side data only (Reference/Train),
    never on Validation or Test.
    """

    def __init__(self, feature_cfg: Dict[str, Any]):
        self._inner = TimeFrequencyFeatureExtractor(feature_cfg)

    def fit(self, train_side_histories: np.ndarray) -> "MVP11FeatureExtractor":
        self._inner.fit(train_side_histories)
        return self

    def transform(self, histories: np.ndarray) -> FeatureBundle:
        return self._inner.transform(histories)

    def fit_transform(self, train_side_histories: np.ndarray) -> FeatureBundle:
        return self._inner.fit_transform(train_side_histories)


def summarize_learned_weights(
    params: Dict[str, Any],
    history_shape: tuple[int, int],
    stft_shape: tuple[int, int, int],
    signal_channels: int = 2,
) -> Dict[str, float]:
    """Decompose learned diagonal weights into signal vs nuisance channels, time, and STFT structure."""
    lam_t = float(params["lambda_t"])
    lam_f = float(params["lambda_f"])
    p_t = np.asarray(params["p_t"], dtype=np.float64)
    p_f = np.asarray(params["p_f"], dtype=np.float64)

    L, C_X = history_shape
    n_ch, n_freqs, n_frames = stft_shape

    pt_lc = p_t.reshape(L, C_X)
    time_sig_ch_share = float(pt_lc[:, :signal_channels].sum())
    time_nuis_ch_share = float(pt_lc[:, signal_channels:].sum())

    pf_cft = p_f.reshape(n_ch, n_freqs, n_frames)
    stft_sig_ch_share = float(pf_cft[:signal_channels].sum())
    stft_nuis_ch_share = float(pf_cft[signal_channels:].sum())
    stft_dc_share = float(pf_cft[:, 0, :].sum())
    stft_non_dc_share = float(pf_cft[:, 1:, :].sum())

    total_sig_share = lam_t * time_sig_ch_share + lam_f * stft_sig_ch_share
    total_nuis_share = lam_t * time_nuis_ch_share + lam_f * stft_nuis_ch_share

    pt_ent = float(-np.sum(p_t * np.log(np.maximum(p_t, 1e-12))) / np.log(len(p_t)))
    pf_ent = float(-np.sum(p_f * np.log(np.maximum(p_f, 1e-12))) / np.log(len(p_f)))

    return {
        "lambda_t": lam_t,
        "lambda_f": lam_f,
        "time_signal_channel_share": time_sig_ch_share,
        "time_nuisance_channel_share": time_nuis_ch_share,
        "stft_signal_channel_share": stft_sig_ch_share,
        "stft_nuisance_channel_share": stft_nuis_ch_share,
        "total_signal_channel_share": total_sig_share,
        "total_nuisance_channel_share": total_nuis_share,
        "stft_dc_share": stft_dc_share,
        "stft_non_dc_share": stft_non_dc_share,
        "p_t_norm_entropy": pt_ent,
        "p_f_norm_entropy": pf_ent,
    }
