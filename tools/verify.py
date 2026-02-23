# Crea template (Fe sec) da s1, valuta su s3 (Ft sec) e salva gli score
#
# Esempio di utilizzo:
#   python tools/verify_eegnet.py '
#     --csv_train (path alle finestre della sessione 1) '
#     --csv_test  (path alle finestre della sessione 3) '
#     --model     (path al modello allenato EEGNet (.pth)) '
#     --norm      (path alle stats di normalizzazione (.npz)) '
#     --enroll_sec 20 --test_sec 10 --win_sec 2 (Fe, Ft, durata finestra) '
#     --dump-test (path al file di output degli score)

import sys
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import torch
sys.path.append(str(Path(__file__).resolve().parents[1]))
from src.eegnet import EEGNet
import csv

# === Genera la matrice di similarità ===
def cosine_similarity_matrix(A, B, eps=1e-7):
    A = A.astype(np.float32, copy=False)
    B = B.astype(np.float32, copy=False)
    # Normalizzo per riga
    A /= (np.linalg.norm(A, axis=1, keepdims=True) + eps)
    B /= (np.linalg.norm(B, axis=1, keepdims=True) + eps)
    return A @ B.T

# === Salva CSV con score,is_genuine, subject (vero), claimed (identità dichiarata) ===
def _dump_scores_csv(path, scores, labels, subjects=None, claimed=None):
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        header = ['score', 'is_genuine']
        if subjects is not None:
            header.append('subject')
        if claimed is not None:
            header.append('claimed')
        w.writerow(header)
        for i, sc in enumerate(scores):
            row = [float(sc), int(labels[i])]
            if subjects is not None:
                row.append(str(subjects[i]))
            if claimed is not None:
                row.append(str(claimed[i]))
            w.writerow(row)

# === Carica il modello, leggendo metadati e pesi ===
def load_model(model_path, device):
    ck = torch.load(model_path, map_location=device)
    arch = ck['arch']
    model = EEGNet(
        n_channels=ck['n_channels'],
        n_classes=ck['n_classes'],
        input_samples=ck['input_samples'],
        F1=arch['F1'], D=arch['D'], kernel_length=arch['kernel_len'],
        dropout=arch['dropout'], emb_dim=arch['emb_dim']
    ).to(device)
    model.load_state_dict(ck['state_dict'])
    model.eval()
    return model

# === Carica da .npz mean e std calcolate sul train, utilizzate per normalizzare coerentemente il set di test ===
def load_norm(norm_path):
    z = np.load(norm_path)
    mean = z['mean'].astype(np.float32)  # (C,1)
    std = z['std'].astype(np.float32)
    return mean, std

# === Carica il csv con le finestre, lo ordina per soggetto e temporalità e lo restituisce ===
def load_windows(index_csv):
    df = pd.read_csv(index_csv)
    # Ordina per soggetto e i0 per temporalità
    if 'i0' in df.columns:
        df = df.sort_values(['subject','i0']).reset_index(drop=True)
    return df

# === Carica i .npy, normalizza per canale con mean/std del train. Converte infine a torch tensor, aggiungendo due dimensioni ===
def npy_to_tensor(path, mean, std):
    x = np.load(path).astype(np.float32)  # (C,T)

    # normalizza con stats di train
    x = (x - mean) / (std + 1e-7)
    xt = torch.from_numpy(x)[None, None, ...]  # (1,1,C,T)
    return xt

# === Restituisce la lista ordinata dei soggetti ===
def subject_list(df):
    return sorted(df['subject'].astype(str).unique().tolist())

# === Enrollment ===
def build_templates(df_train, model, device, mean, std, win_sec, enroll_sec):
    subj_ids = subject_list(df_train) # lista dei soggetti
    Fe = int(round(enroll_sec / win_sec)) # Calcola num di finestre necessarie per generare il template
    templates = {}  
    # per ogni soggetto s:
    for s in subj_ids:
        rows = df_train[df_train['subject'].astype(str) == s] # filtro per il soggetto
        rows = rows.sort_values('i0') if 'i0' in rows.columns else rows # ordino temporalmente le finestre
        rows = rows.head(Fe) # seleziono le prime Fe righe
        embs = [] # Lista di accumulo per embeddings
        # per ogni path delle finestre selezionate
        for p in rows['save_path'].tolist():
            xt = npy_to_tensor(p, mean, std).to(device) # to tensor
            with torch.no_grad():
                e = model(xt, return_embedding=True, l2_normalize=True).cpu().numpy()[0] # restituisce l'embedding di xt a norma 1
            embs.append(e)
        if len(embs) == 0:
            continue
        templates[s] = np.mean(np.vstack(embs), axis=0, keepdims=True)  # (1,d) media degli embedding 
    return templates  # dict subj -> (1,d)

# === Test embedding ===
def build_test_embeddings(df, model, device, mean, std, win_sec, test_sec):
    subj_ids = subject_list(df) # lista dei soggetti
    Ft = int(round(test_sec / win_sec)) # Calcola num di finestre necessarie per il test
    test_blocks = []  # lista (soggetto, (1,d))
    # per ogni soggetto s:
    for s in subj_ids:
        rows = df[df['subject'].astype(str) == s]  # filtro per il soggetto
        rows = rows.sort_values('i0') if 'i0' in rows.columns else rows  # ordino temporalmente le finestre
        rows = rows.head(Ft)  # seleziono le prime Ft righe
        embs = []  # Lista di accumulo per embeddings
        # per ogni path delle finestre selezionate
        for p in rows['save_path'].tolist():
            xt = npy_to_tensor(p, mean, std).to(device) 
            with torch.no_grad():
                e = model(xt, return_embedding=True, l2_normalize=True).cpu().numpy()[0]  # restituisce l'embedding di xt a norma 1
            embs.append(e)
        if len(embs) == 0:
            continue
        test_blocks.append((s, np.mean(np.vstack(embs), axis=0, keepdims=True)))  # aggiunge al risultato la coppia (soggetto, emb_medio)
    return test_blocks

# === Fase di Test ===
def score_all(templates, test_blocks):
    """
    Genera confronti contro TUTTI i template:
      - y_true: 1 se claimed == true_subject, altrimenti 0
      - scores: similarità (coseno) verso ciascun template
      - true_subjects: soggetto reale della finestra
      - claimed_subjects: identità dichiarata (template confrontato)

    Ritorna: (y_true, scores, true_subjects, claimed_subjects) come np.array
    """

    # Ordine deterministico dei template 
    subjects = sorted(templates.keys())

    # Matrice template (U, d)
    Tmat = np.vstack([templates[s] for s in subjects])
    U = Tmat.shape[0] # numero di colonne di punteggi (uno per template)

    # Dizionario che mappa ogni soggetto all'indice di colonna 
    subj_to_idx = {s: i for i, s in enumerate(subjects)}

    # Liste per risultati
    y_true = [] # 0/1 per ogni coppia (test,template)
    scores = [] # similarità coseno per quella coppia
    true_subjects = [] # soggetto reale della finestra di test
    claimed_subjects = [] # soggetto dichiarato, ovvero il template contro cui si sta confrontando

    # itero su ciascun blocco di test (s è il soggetto della finestra, E è l'embedding)
    for s, E in test_blocks:
        E = np.asarray(E) # converto E a np.ndarray
        if E.ndim == 1:
            E = E[None, :]           # (1, d)
        # Similarità verso tutti i template: (n, U)
        S = cosine_similarity_matrix(E, Tmat) # calcolo la matrice di similarità tra ogni riga di E e ogni riga di Tmat (Scores matrix)

        # indice colonna genuina per questo soggetto
        if s not in subj_to_idx:
            raise KeyError(f"Subject '{s}' non presente tra i template!")
        si = subj_to_idx[s]

        n = S.shape[0]


        # Costruisco una matrice y di etichette di forma (n,U), dove
        # ogni riga ha tutti zeri tranne nella colonna si (genuina)
        y = np.zeros((n, U), dtype=int)
        y[:, si] = 1

        # Accumulo
        y_true.extend(y.ravel())              # n*U elementi
        scores.extend(S.ravel())              # n*U elementi
        true_subjects.extend([s] * (n * U))   # soggetto reale ripetuto
        # claimed: sequenza dei template ripetuta per ogni riga
        claimed_subjects.extend(subjects * n)

    # Le listr vengono convertite in np.ndarray (1D)
    return (np.array(y_true, dtype=int),
            np.array(scores, dtype=float),
            np.array(true_subjects),
            np.array(claimed_subjects))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--csv_train', required=True, help="path al .csv della sessione 1")
    ap.add_argument('--csv_test',  required=True, help="path al .csv della sessione 3")
    ap.add_argument('--model',     required=True, help="path al .pth salvato in train (con pesi e iperparametri)")
    ap.add_argument('--norm',      required=True, help="path al .npz con mean e std calcolati su train")
    ap.add_argument('--win_sec', type=float, default=2.0, help="durata della finestra")
    ap.add_argument('--enroll_sec', type=float, default=20.0, help="secondi totali per template (Fe)")
    ap.add_argument('--test_sec',   type=float, default=10.0, help="secondi totali per test (Ft)")
    ap.add_argument('--cpu', action='store_true', help="forza l'inferenza su cpu se presente")

    ap.add_argument('--dump-test', type=str, required=True, default=None,
                    help="salva gli score della TEST in un CSV (score,is_genuine,subject,claimed).")

    args = ap.parse_args()

    # utilizzo GPU
    device = torch.device('cuda' if torch.cuda.is_available() and not args.cpu else 'cpu')
    # ricostruisco EEGNet
    model = load_model(args.model, device)
    # carico mean e std 
    mean, std = load_norm(args.norm)

    # leggo i 2 csv delle sessioni 1 e 3
    df_tr = load_windows(args.csv_train)
    df_te = load_windows(args.csv_test)

    # Template da train (s1)
    templates = build_templates(df_tr, model, device, mean, std, win_sec=args.win_sec, enroll_sec=args.enroll_sec)

    # TEST
    test_blocks = build_test_embeddings(df_te, model, device, mean, std, win_sec=args.win_sec, test_sec=args.test_sec)
    y_te, s_te, subj_te, cl_te = score_all(templates, test_blocks)

    y_te = y_te.astype(int)
    s_te = s_te.astype(float)

    if args.dump_test is not None:
      _dump_scores_csv(args.dump_test, s_te, y_te, subj_te, cl_te)
      print(f"[TEST] Scores salvati in: {args.dump_test}")

if __name__ == '__main__':
    main()
