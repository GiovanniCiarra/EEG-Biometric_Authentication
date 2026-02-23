# Prende i .mat, estrae i segmenti EC/EO/REST dai meta eventi, fa windowing e applica preprocessing standard.
# Salva poi ogni finestra in .npy e registra tutto in un CSV
# NOTA: Nel preprocessing manca la normalizzazione globale (z-score), che verrà fatta in fase di training, usando solo le statistiche di train

# Esempio di utilizzo:
#   python tools/build_windows.py --root "../BED_Dataset/RAW_PARSED" '
#     --out_dir ./windows_ec_s1 '
#     --session s1 '
#     --protocol EC '
#     --config baseline.yaml '

import sys
from pathlib import Path
import argparse
import os
from pathlib import Path as _Path
import numpy as np
import pandas as pd
import yaml

sys.path.append(str(Path(__file__).resolve().parents[1]))
from src.bed_events import load_mat_flex, extract_event_table, find_protocol_segments, read_bed_eeg
from src.preproc import preprocess_window

def segment_indices(start, end, fs, win_sec, overlap):
    # Generatore di indici (i0, i1) per finestre scorrevoli in campioni
    step = int(win_sec * fs * (1 - overlap))
    wlen = int(win_sec * fs) # lunghezza in campioni della finestra
    i = start
    while i + wlen <= end:
        yield (i, i + wlen) # coppia (i0, i1) della finestra
        i += step

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True, help='Cartella con .mat (RAW_PARSED)')
    ap.add_argument('--out_dir', required=True, help='Cartella di output per finestre .npy e CSV indice')
    ap.add_argument('--config', default='baseline.yaml', help='File di configurazione YAML')
    ap.add_argument('--session', choices=['s1', 's2', 's3'], required=True, help='Sessione da estrarre')
    ap.add_argument('--protocol', choices=['EC', 'EO', 'REST'], required=True, help='Protocollo (EC/EO/REST)')
    ap.add_argument('--win_sec', type=float, default=None, help='Durata finestra in secondi (override)')
    ap.add_argument('--overlap', type=float, default=None, help='Overlap frazionale (0.0 = no overlap) (override)')
    args = ap.parse_args()

    # Leggo baseline.yaml
    with open(args.config, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)

    # Prendo i dati dallo YAML
    fs_in = cfg['data']['fs_original']          # 256 in BED
    fs_out = cfg['data']['downsample_hz']       # 128 dopo downsample
    band = tuple(cfg['data']['bandpass_hz']) if cfg['data'].get('bandpass_hz') else None
    notch = cfg['data'].get('notch_hz', 50)
    car = cfg['preproc'].get('car', True)
    do_z = cfg['preproc'].get('zscore', True)

    win_sec = args.win_sec if args.win_sec is not None else cfg['data']['window_sec']
    overlap = args.overlap if args.overlap is not None else cfg['data']['overlap']

    # Creo l'output
    out_dir = _Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    index_rows = []

    # scorro ricorsivamente i .mat di BED
    for dirpath, _, files in os.walk(args.root):
        for fn in files:
            if not fn.lower().endswith('.mat'):
                continue
            # filtro quelli che contengono nel nome s1/s2/s3
            # Prendo ID soggetto dal nome file (s1,...,s21)
            sess = str(_Path(fn).stem.split('_')[1])

            wanted_sess = str(args.session)
            if sess != wanted_sess:
                continue
            
            path = os.path.join(dirpath, fn) # path del .mat
            try:
                matobj = load_mat_flex(path) # apro il .mat

                # 1) Eventi -> (onset, offset) in CAMPIONI
                rows = extract_event_table(matobj) # Ritorna le righe con onset, offset in campioni, divisi per protocolli
                segs = find_protocol_segments(rows, proto=args.protocol) # Filtra rows, filtrando solo il protocollo richiesto
                if not segs:
                    continue

                # 2) EEG grezzo (C=14, T)
                X = read_bed_eeg(matobj) # Ritorna l'EEG grezzo utile da recordings del .mat

                # Per ogni segmento trovato in segs, applica segment_indices e taglia la finestra win
                for (a, b) in segs:
                    for (i0, i1) in segment_indices(a, b, fs_in, win_sec, overlap):
                        win = X[:, i0:i1]  # (C, wlen campioni a Fs_in)
                        # da ogni finestra win, si produce una finestra pre-processata x_proc
                        x_proc = preprocess_window(
                            win,
                            fs_in=fs_in,
                            band=band,
                            notch_hz=notch,
                            fs_out=fs_out,
                            car=car,
                            do_zscore=do_z,
                        )

                        # Prendo ID soggetto dal nome file (s1,...,s21)
                        subj = _Path(fn).stem.split('_')[0] 

                        # Salvo ogni finestra in save_path
                        save_path = out_dir / f"{subj}_{args.session}_{args.protocol}_{i0}_{i1}.npy"
                        np.save(save_path, x_proc.astype(np.float32))

                        # Aggiungo una riga al csv indice finale
                        index_rows.append({
                            'file': path,
                            'save_path': str(save_path),
                            'subject': subj,
                            'session': args.session,
                            'protocol': args.protocol,
                            'i0': i0,
                            'i1': i1,
                            'fs_out': fs_out,
                            'C': x_proc.shape[0],
                            'T': x_proc.shape[1]
                        })

            except Exception as e:
                print(f"[WARN] {path}: {e}")
                continue

    # Scrivo il csv finale
    df = pd.DataFrame(index_rows)
    out_csv = out_dir / f"index_{args.session}_{args.protocol}.csv"
    df.to_csv(out_csv, index=False)
    print(f"Salvati {len(df)} windows in {out_dir}; indice: {out_csv}")

if __name__ == '__main__':
    main()
