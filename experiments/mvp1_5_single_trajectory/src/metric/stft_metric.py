"""Historical STFT log-magnitude representation."""
import numpy as np
from scipy.signal import stft


def stft_features(history: np.ndarray, config: dict) -> np.ndarray:
    _, _, spectrum = stft(
        history.transpose(0, 2, 1), window="hann", nperseg=config["nperseg"],
        noverlap=config["noverlap"], axis=-1, boundary="zeros", padded=True,
    )
    return np.log1p(np.abs(spectrum)).reshape(len(history), -1)
