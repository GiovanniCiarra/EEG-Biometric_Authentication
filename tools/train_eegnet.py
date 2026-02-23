# Addestra EEGNet per identificazione su s1/s2 (EC), salva modello e stats di normalizzazione.
#
# Esempio:
#   python tools/train_eegnet.py '
#     --train1_csv ./s1_train.csv '
#     --train2_csv ./s2_train.csv '
#     --val1_csv   ./s1_val.csv '
#     --val2_csv   ./s2_val.csv '
#     --model_out ./models/eegnet_ec_s1.pth '
#     --norm_out  ./models/norm_stats_ec_s1.npz
#     --F1 , --D, --kernel_len, --dropout, --emb_dim, --lr, --batch_size, --epochs, --patience

import sys
from pathlib import Path
import argparse
import os
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, ConcatDataset
import torch.nn as nn
sys.path.append(str(Path(__file__).resolve().parents[1]))
from src.eegnet import EEGNet

import matplotlib
matplotlib.use("Agg")  
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay


class EEGWindowsDataset(Dataset):
    def __init__(self, df, mean=None, std=None, enforce_T=None, label_map=None, drop_unknown_labels=False):

        # tengo solo le colonne utili
        self.paths = df['save_path'].tolist()
        self.subjects = df['subject'].astype(str).tolist()
        # ordina per i0 per dare coerenza temporale (utile per Fe/Ft)
        if 'i0' in df.columns:
            order = np.argsort(df['i0'].values)
            self.paths = [self.paths[i] for i in order]
            self.subjects = [self.subjects[i] for i in order]

        # label mapping
        if label_map is None:
            uniq = sorted(list(set(self.subjects)))
            self.label_map = {s:i for i,s in enumerate(uniq)}
        else:
            self.label_map = dict(label_map)  # copia

        self.labels = np.array([self.label_map[s] for s in self.subjects], dtype=np.int64)

        self.mean = mean
        self.std = std
        self.enforce_T = enforce_T  # se non None, crop a questa lunghezza

        # determina C,T da primo file
        x0 = np.load(self.paths[0])
        self.C, self.T = x0.shape[0], x0.shape[1]
        if enforce_T is not None and self.T != enforce_T:
            self.T = enforce_T

    # Numero di campioni (finestre) nel dataset
    def __len__(self):
        return len(self.paths)


    def __getitem__(self, idx):
        x = np.load(self.paths[idx]).astype(np.float32)  # (C,T)
        # crop/pad se necessario
        if self.enforce_T is not None:
            T = x.shape[1]
            if T > self.enforce_T:
                x = x[:, :self.enforce_T]
            elif T < self.enforce_T:
                pad = np.zeros((x.shape[0], self.enforce_T - T), dtype=np.float32)
                x = np.concatenate([x, pad], axis=1)
        # normalizza
        if self.mean is not None and self.std is not None:
            x = (x - self.mean) / (self.std + 1e-7)
        y = self.labels[idx]
        # converte in tensori pytorch: (1,C,T)
        xt = torch.from_numpy(x)[None, ...]
        yt = torch.tensor(y, dtype=torch.long)
        return xt, yt

def compute_norm_stats(df):
    paths = df['save_path'].tolist()
    # somma per canale
    s = None    # somma valori su tutte le finestre e su tutti i tempi
    ss = None   # somma dei quadrati
    n = 0       # totale dei campioni temporali visti
    for p in paths:
        x = np.load(p).astype(np.float64)  # (C,T)
        if s is None:
            s = x.sum(axis=1)
            ss = (x**2).sum(axis=1)
        else:
            s += x.sum(axis=1)
            ss += (x**2).sum(axis=1)
        n += x.shape[1]
    mean = s / n
    var = ss / n - mean**2
    std = np.sqrt(np.maximum(var, 1e-10))
    # Ritorno mean e std da usare nel dataset
    return mean.astype(np.float32)[:, None], std.astype(np.float32)[:, None]

def _save_curves(history_df: pd.DataFrame, out_base: Path):
    """salva CSV e curve loss/accuracy."""
    # CSV completo
    csv_path = out_base.with_suffix('')  # rimuove .pth
    csv_path = csv_path.parent / (csv_path.name + "_history.csv")
    history_df.to_csv(csv_path, index=False)

    # Loss curve
    plt.figure(figsize=(6,4))
    plt.plot(history_df['epoch'], history_df['train_loss'], label='train_loss')
    if 'val_loss' in history_df.columns and history_df['val_loss'].notna().any():
        plt.plot(history_df['epoch'], history_df['val_loss'], label='val_loss')
    plt.xlabel('Epoch'); plt.ylabel('Loss'); plt.title('Loss Curve'); plt.legend(); plt.grid(True, alpha=0.3)
    loss_png = out_base.with_suffix('')
    loss_png = loss_png.parent / (loss_png.name + "_loss_curve.png")
    plt.tight_layout(); plt.savefig(loss_png, dpi=150); plt.close()

    # Accuracy curve
    plt.figure(figsize=(6,4))
    plt.plot(history_df['epoch'], history_df['train_acc'], label='train_acc')
    if 'val_acc' in history_df.columns and history_df['val_acc'].notna().any():
        plt.plot(history_df['epoch'], history_df['val_acc'], label='val_acc')
    plt.xlabel('Epoch'); plt.ylabel('Accuracy'); plt.title('Accuracy Curve'); plt.legend(); plt.grid(True, alpha=0.3)
    acc_png = out_base.with_suffix('')
    acc_png = acc_png.parent / (acc_png.name + "_acc_curve.png")
    plt.tight_layout(); plt.savefig(acc_png, dpi=150); plt.close()

def _save_confusion_matrix(model, val_loader, class_names, device, out_base: Path):
    # valuta su validation e salva confusion matrix
    if val_loader is None:
        return
    model.eval()
    ys = []
    ps = []
    with torch.no_grad():
        for x, y in val_loader:
            x = x.to(device)
            logits = model(x)
            pred = logits.argmax(dim=1).cpu().numpy().tolist()
            ps.extend(pred)
            ys.extend(y.numpy().tolist())
    if len(ys) == 0:
        return
    cm = confusion_matrix(ys, ps, labels=list(range(len(class_names))))
    fig, ax = plt.subplots(figsize=(7,6))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    disp.plot(ax=ax, cmap='Blues', colorbar=True, xticks_rotation=45)
    ax.set_title('Confusion Matrix (Validation)')
    plt.tight_layout()
    cm_png = out_base.with_suffix('')
    cm_png = cm_png.parent / (cm_png.name + "_confusion_matrix.png")
    plt.savefig(cm_png, dpi=150)
    plt.close()

def train(args):
    #Creo le cartelle di output
    os.makedirs(Path(args.model_out).parent, exist_ok=True)
    if args.norm_out:
        os.makedirs(Path(args.norm_out).parent, exist_ok=True)

    #leggo i due csv
    dft1 = pd.read_csv(args.train1_csv)
    dft2 = pd.read_csv(args.train2_csv)
    # concateno riga per riga
    dftt = pd.concat([dft1, dft2], ignore_index=True)

    dfv1 = pd.read_csv(args.val1_csv)
    dfv2 = pd.read_csv(args.val2_csv)
    # concateno riga per riga
    dfvt = pd.concat([dfv1, dfv2], ignore_index=True)


    # normalizzazione solo da train
    mean, std = compute_norm_stats(dftt)


    # dataset split
    train_set = EEGWindowsDataset(dftt, mean=mean, std=std, enforce_T=args.input_T)
    val_set = EEGWindowsDataset(dfvt, mean=mean, std=std, enforce_T=args.input_T,
                                label_map=train_set.label_map, drop_unknown_labels=True)

    """"
    Se uso solo un csv per train e uno per val

    #mean, std = compute_norm_stats(args.train_csv)
    #train_set = EEGWindowsDataset(args.train_csv, mean=mean, std=std, enforce_T=args.input_T, )
    #val_set = EEGWindowsDataset(args.val_csv, mean=mean, std=std, enforce_T=args.input_T, 
    #                            label_map=train_set.label_map, drop_unknown_labels=True) if args.val_csv else None

    """
    

    # Prende numero di canali, lunghezza T e numero di classi
    n_ch = train_set.C
    T = train_set.T
    n_classes = len(train_set.label_map)

    # Uso la GPU
    device = torch.device('cuda' if torch.cuda.is_available() and not args.cpu else 'cpu')

    # Istanzio EEGNet con gli hyperparameters passati in args
    model = EEGNet(
        n_channels=n_ch,
        n_classes=n_classes,
        input_samples=T,
        F1=args.F1, D=args.D, kernel_length=args.kernel_len,
        dropout=args.dropout, emb_dim=args.emb_dim
    ).to(device)

    # Ottimizzatore Adam e CrossEntropyLoss (normale)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    crit = nn.CrossEntropyLoss()

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, num_workers=0) if val_set else None

    # variabili per Early Stopping
    best_val = None
    patience = args.patience
    epochs_no_improve = 0

    # traccia gli andamenti per plotting
    history = {
        'epoch': [],
        'train_loss': [],
        'train_acc': [],
        'val_loss': [],
        'val_acc': []
    }

    # copia dei pesi migliori in RAM
    best_state_dict = None

    # Ciclo di training
    for epoch in range(1, args.epochs+1):
        model.train()
        tot_loss = 0.0
        correct = 0
        n_samp = 0
        for x, y in train_loader:
            x = x.to(device)  # (B,1,C,T)
            y = y.to(device)
            opt.zero_grad()             # Azzera i gradienti
            logits = model(x)           # Ottiene i logits
            loss = crit(logits, y)      # CrossEntropy
            loss.backward()             # Calcola i gradienti
            opt.step()                  # Aggiorna i pesi
            tot_loss += loss.item() * x.size(0)
            pred = logits.argmax(dim=1)
            correct += (pred == y).sum().item()
            n_samp += x.size(0)
        train_loss = tot_loss / max(n_samp, 1)
        train_acc = correct / max(n_samp, 1)

        if val_loader:
            model.eval()
            v_tot = 0.0
            v_corr = 0
            v_n = 0
            with torch.no_grad():
                for x, y in val_loader:
                    x = x.to(device)
                    y = y.to(device)
                    logits = model(x)
                    loss = crit(logits, y)
                    v_tot += loss.item() * x.size(0)
                    v_corr += (logits.argmax(dim=1) == y).sum().item()
                    v_n += x.size(0)
            val_loss = v_tot / max(v_n, 1)
            val_acc = v_corr / max(v_n, 1)
            metric = -val_loss  # early stopping su loss val
        else:
            val_loss = float('nan')
            val_acc = float('nan')
            metric = -train_loss

        print(f"[{epoch:03d}] train_loss={train_loss:.4f} acc={train_acc:.3f} | val_loss={val_loss:.4f} acc={val_acc:.3f}")

        # aggiorna storico
        history['epoch'].append(epoch)
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)

        # Salvataggio best
        if best_val is None or metric > best_val:
            best_val = metric
            torch.save({'state_dict': model.state_dict(),
                        'n_channels': n_ch,
                        'input_samples': T,
                        'n_classes': n_classes,
                        'arch': dict(F1=args.F1, D=args.D, kernel_len=args.kernel_len,
                                     dropout=args.dropout, emb_dim=args.emb_dim)},
                       args.model_out)
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"Early stopping a epoch {epoch}.")
                break

    # salva curve (CSV + PNG)
    history_df = pd.DataFrame(history)
    _save_curves(history_df, Path(args.model_out))

    # ricarica i pesi migliori e salva confusion matrix su validation
    if best_state_dict is not None:
        model.load_state_dict(best_state_dict)
    if val_loader:
        # ricava i nomi classe nell'ordine corretto (indice -> soggetto)
        class_names = [None] * n_classes
        for s, idx in train_set.label_map.items():
            class_names[idx] = s
        _save_confusion_matrix(model, val_loader, class_names, device, Path(args.model_out))

    if args.norm_out:
        np.savez(args.norm_out, mean=mean, std=std)
    print(f"Modello salvato in: {args.model_out}")
    if args.norm_out:
        print(f"Statistiche normalizzazione salvate in: {args.norm_out}")

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--train1_csv', required=True)
    ap.add_argument('--train2_csv', required=True)
    ap.add_argument('--val1_csv', default=None)
    ap.add_argument('--val2_csv', required=True)

    ap.add_argument('--model_out', required=True)
    ap.add_argument('--norm_out', default=None)

    ap.add_argument('--F1', type=int, default=8)
    ap.add_argument('--D', type=int, default=2)
    ap.add_argument('--kernel_len', type=int, default=64)
    ap.add_argument('--dropout', type=float, default=0.5)
    ap.add_argument('--emb_dim', type=int, default=64)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--batch_size', type=int, default=64)
    ap.add_argument('--epochs', type=int, default=400)
    ap.add_argument('--patience', type=int, default=20)
    ap.add_argument('--input_T', type=int, default=None, help="Forza lunghezza T (campioni) se diversa")
    ap.add_argument('--cpu', action='store_true')
    return ap.parse_args()

if __name__ == '__main__':
    args = parse_args()
    train(args)
