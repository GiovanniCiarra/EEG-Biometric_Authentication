# Sono presenti tutte le funzioni utilizzate per la fase di preprocesing

import numpy as np
from scipy.signal import iirnotch, filtfilt, butter, resample_poly

# === Filtri ===
def notch_filter(x, fs, notch_hz=60.0, q=30.0):
  if notch_hz is None or notch_hz <= 0:
    return x
  b, a = iirnotch(w0=notch_hz/(fs/2), Q=q)
  return filtfilt(b, a, x, axis=-1)

def bandpass_filter(x, fs, band=(8.0, 30.0), order=4):
  if band is None:
    return x
  low, high = band
  nyq = fs / 2.0
  b, a = butter(order, [low/nyq, high/nyq], btype='band')
  return filtfilt(b, a, x, axis=-1)

def apply_car(x):
  # x: (C, T)
  mean = np.mean(x, axis=0, keepdims=True)
  return x-mean

def downsample(x, fs_in, fs_out):
  if fs_out is None or fs_out == fs_in:
    return x
  # Uso resample_poly per preservare forma d'onda
  gcd = np.gcd(int(fs_in), int(fs_out))
  up = fs_out // gcd
  down = fs_in // gcd
  return resample_poly(x, up, down, axis=-1)

def zscore_per_channel(x, mean=None, std=None, eps=1e-7):
  # x: (C, T)
  if mean is None:
    mean = np.mean(x, axis=-1, keepdims=True)
  if std is None:
    std = np.std(x, axis=-1, keepdims=True)
  return (x-mean) / (std + eps), mean, std


# --- Pipeline HAPPE‑like --
def preprocess_window(x, fs_in=256, band=(8.0,30.0), notch_hz=50.0, 
                      fs_out=128, car=True, do_zscore=False, 
                      stats=None):
  #x: np.ndarray (C, T)
  #return: x_proc

  # 1) Notch
  y = notch_filter(x, fs_in, notch_hz)
  # 2) Band‑pass
  y = bandpass_filter(y, fs_in, band)
  # 3) CAR
  if car:
    y = apply_car(y)
  # 4) Downsample
  y = downsample(y, fs_in, fs_out)
  # 5) Z‑score (se richiesto)
  if do_zscore:
    if stats is None:
      y, _, _ = zscore_per_channel(y)
    else:
      mean, std = stats
      y, _, _ = zscore_per_channel(y, mean=mean, std=std)

  return y