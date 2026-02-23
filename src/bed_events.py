# Gestione degli eventi del dataset (utile alla costruzione delle finestre)
"""
I file del dataset BED RAW_PARSED hanno:
    - recording: T x 17
        col 1: contatore (0..255)        [idx 0]
        col 2: costante                  [idx 1]
        col 3..16: 14 canali EEG         [idx 2..15]
        col 17: timestamp float          [idx 16]
    - events: N x 3
        col 1: start_time (float)
        col 2: end_time   (float)
        col 3: struct MATLAB (Field[]/Value[] oppure campi diretti)

Questo file espone:
    - load_mat_flex(path) -> ('v7', dict)
    - read_bed_eeg(matobj) -> np.ndarray (C=14, T)
    - extract_event_table(matobj, cfg=None) -> list[{label, onset, offset}] (indici in CAMPIONI)
    - find_protocol_segments(rows, cfg, proto) -> [(onset, offset)] per EC/EO/REST
    - summarize_events(root, cfg) -> (dict path->label_counts, set labels)
"""

from typing import Any, Dict, List, Tuple, Optional
import os
import numpy as np
from scipy.io import loadmat


# ********** Apertura .mat **********
def load_mat_flex(path: str):
    try:
        m = loadmat(path, squeeze_me=True, struct_as_record=False)
        return ('v7', m)
    except NotImplementedError:
        pass


# ********** Utilità per stringhe **********
def _canon(s: str) -> str:
    # Canonizza una stringa: strip + upper
    return (s or "").strip().upper()


# ********** Lettura dei file recording / events **********

def _read_recording_v7(m: dict) -> np.ndarray:
    if 'recording' not in m:
        raise RuntimeError("Chiave 'recording' mancante (v7).")
    rec = np.array(m['recording'])
    if rec.ndim != 2 or rec.shape[1] < 17:
        raise RuntimeError(f"'recording' shape inattesa: {rec.shape}")
    return rec  # (T,17)

def _read_events_v7(m: dict) -> np.ndarray:
    if 'events' not in m:
        raise RuntimeError("Chiave 'events' mancante (v7).")
    ev = np.array(m['events'])
    if ev.ndim != 2 or ev.shape[1] < 3:
        raise RuntimeError(f"'events' shape inattesa: {ev.shape}")
    return ev  # (N,3)


def read_bed_eeg(matobj) -> np.ndarray:
    # Restituisce EEG (C=14, T) da recording[:, 2:16]
    kind, obj = matobj
    rec = _read_recording_v7(obj)
    return rec[:, 2:16].T  # (14, T)


def meta_to_dict(meta):
    # Converte la struct MATLAB 'meta' in un dict {KEY: VALUE} normalizzato.

    if meta is None:
        return {}

    # srotola eventuale array 1x1 annidato
    m = meta
    while isinstance(m, np.ndarray) and m.size == 1:
        m = m.item()

    # oggetto con attributi (mat_struct di SciPy)
    if hasattr(m, "__dict__"):
        out = {}
        for name, val in m.__dict__.items():
            if name.startswith("__"):
                continue
            if isinstance(val, np.ndarray) and val.dtype == object and val.size == 1:
                val = val.item()
            out[_canon(str(name))] = _canon(str(val))
        if out:
            return out
        
# ********** Label mapping e tempi→campioni **********

def _to_float(x: Any) -> Optional[float]:
    try:
        return float(x)
    except Exception:
        return None

# Mappa tempi reali a campioni
def _timestamps_to_index(ts: np.ndarray, t: float, left: bool = True) -> Optional[int]:
    if t is None or np.isnan(t):
        return None
    idx = int(np.searchsorted(ts, t, side='left' if left else 'right'))
    return max(0, min(idx, len(ts)))

# Estraggo dal dizionario meta restituendo label normalizzate per ogni tipo di protocollo
def label_from_meta(meta: Dict[str, str]) -> str:
    stim = meta.get('STIMULI', '')
    oc   = meta.get('OPEN_CLOSED', '')
    if stim == 'EYES':
        if oc == 'OPEN':
            return 'EYES_OPEN'
        if oc == 'CLOSED':
            return 'EYES_CLOSED'
        return 'EYES'
    if stim == 'REST':
        return 'REST'
    if stim in ('SSVEP'):
        return 'SSVEP'
    if stim == 'IMAGE':
        return 'IMAGE'
    if stim == 'COGNITIVE':
        return 'COGNITIVE'
    return f"OTHER:{stim}" if stim else "OTHER"


# Converte gli 'events' BED in righe {label, onset, offset}, con onset/offset in campioni.
# Mappa i tempi reali usando recording[:,16] (timestamp).
def extract_event_table(matobj) -> List[Dict[str, int]]:

    kind, obj = matobj
    rec = _read_recording_v7(obj) 
    ev  = _read_events_v7(obj)    

    ts = rec[:, 16].astype(float)  # timestamp per campione
    rows: List[Dict[str, int]] = []
    
    # Per ogni riga di events, prendo t0,t1 e il meta
    for i in range(ev.shape[0]):
        t0 = _to_float(ev[i, 0])
        t1 = _to_float(ev[i, 1])
        meta_obj = ev[i, 2]

        # meta → dict 
        try:
            meta = meta_to_dict(meta_obj)
        except Exception:
            meta = {}

        lab = label_from_meta(meta)

        i0 = _timestamps_to_index(ts, t0, left=True)  if t0 is not None else 0
        i1 = _timestamps_to_index(ts, t1, left=False) if t1 is not None else len(ts)
        if i0 is None or i1 is None or i1 <= i0:
            continue

        rows.append({'label': lab, 'onset': int(i0), 'offset': int(i1)})

    return rows


# ********** Filtri per protocollo & somamrio eventi **********

# Mappa proto alla label corretta e filtra rows per quella label, restituendo le tuple (onset, offset)
def find_protocol_segments(rows: List[Dict[str, int]], proto: str = 'EC') -> List[Tuple[int, int]]:
    target = {
        'EC': 'EYES_CLOSED',
        'EO': 'EYES_OPEN',
        'REST': 'REST',
    }.get(proto.upper(), proto.upper())
    return [(int(r['onset']), int(r['offset'])) for r in rows if r.get('label', '').upper() == target]

# Conta quante etichette compaiono in ogni file
def summarize_events(root: str) -> Tuple[Dict[str, Dict[str, int]], set]:
    summary: Dict[str, Dict[str, int]] = {}
    labels_global = set()
    for dirpath, _, files in os.walk(root):
        for fn in files:
            if not fn.lower().endswith('.mat'):
                continue
            path = os.path.join(dirpath, fn)
            try:
                matobj = load_mat_flex(path)
                rows = extract_event_table(matobj)
                cnt: Dict[str, int] = {}
                for r in rows:
                    lab = r['label']
                    cnt[lab] = cnt.get(lab, 0) + 1
                    labels_global.add(lab)
                summary[path] = cnt
            except Exception as e:
                summary[path] = {'__error__': str(e)}
    return summary, labels_global
