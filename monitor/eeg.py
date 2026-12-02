"""Display EEG: the model's 18 bipolar channels, filtered causally so no displayed sample depends on later EEG."""

from __future__ import annotations

from pathlib import Path

import mne
import numpy as np
from scipy.signal import butter, sosfilt

from helsinki.io import is_dataless
from helsinki.preprocessing import BIPOLAR_NAMES, FS_IN, bipolar_montage, find_gaps, select_eeg

CHANNELS = BIPOLAR_NAMES
DISPLAY_FS = 64
DISPLAY_BAND_HZ = (0.5, 30.0)


def load_display_eeg(path: Path) -> np.ndarray | None:
    """(18, n) µV at DISPLAY_FS with NaN in recording gaps, or None if the EDF is not on disk.

    iCloud placeholders count as missing: opening one would start a download.
    """
    if not path.exists() or is_dataless(path):
        return None
    raw = mne.io.read_raw_edf(path, preload=True, verbose="error")
    if raw.info["sfreq"] != FS_IN:
        raise ValueError(f"{path.name}: expected {FS_IN} Hz, got {raw.info['sfreq']} Hz")
    eeg = select_eeg(raw)
    bipolar = bipolar_montage(eeg)

    # Filter each stretch between gaps on its own so gap edges do not ring into valid EEG.
    sos = butter(4, DISPLAY_BAND_HZ, btype="bandpass", fs=FS_IN, output="sos")
    display = np.full(bipolar.shape, np.nan)
    edges = [0, *(sample for gap in find_gaps(eeg) for sample in gap), bipolar.shape[1]]
    for start, stop in zip(edges[::2], edges[1::2]):
        if stop > start:
            display[:, start:stop] = sosfilt(sos, bipolar[:, start:stop], axis=1)

    # The 30 Hz low-pass keeps aliasing small at the new 32 Hz Nyquist frequency.
    return display[:, ::int(FS_IN // DISPLAY_FS)].astype(np.float32)
