# A partire dal csv scores_test.csv, produce tutti i risultati e i grafici

# Esempio di utilizzo:
#   python plot_eval.py --csv-test scores_test.csv --out ./eval_out
  
# Output:
#  - eval_out/metrics_test.txt
#  - eval_out/roc_test.png, out/det_test.png
#  - eval_out/thresholds_test.csv (thr, FAR, FRR, TPR, FPR)

import argparse
import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score, RocCurveDisplay, det_curve
from scipy.stats import norm

def probit(p):
    return norm.ppf(p)

# === Carico i csv e lo ritorno, diviso inoltre per score, genuini/impostori, soggetti === 
def load_csv(path):
    df = pd.read_csv(path)
    if 'score' not in df.columns or 'is_genuine' not in df.columns:
        raise ValueError(f"{path}: mancano colonne richieste 'score' e/o 'is_genuine'")
    s = df['score'].astype(float).values
    y = df['is_genuine'].astype(int).values
    subj = df['subject'].astype(str).values if 'subject' in df.columns else None
    claimed = df['claimed'].astype(str).values if 'claimed' in df.columns else None
    return s, y, subj, claimed, df


# === crea un csv con tutte le soglie testate e le metriche === 
def save_threshold_table(out_csv, thr, fpr, fnr, tpr):
    df = pd.DataFrame({
        'threshold': thr,
        'FPR': fpr,
        'TPR': tpr,
        'FNR': fnr
    })
    df.to_csv(out_csv, index=False)

# === Calcolo le metriche e genero i grafici ===
def eval_set(name, in_path, out_dir):
    scores, labels, subjects, claimed, df = load_csv(in_path)

    # === 1) Punti ROC (FPR, FNR, thresholds) ===
    # labels: 1=genuino, 0=impostore | scores: similarità (alto = genuino)
    fpr,tpr,thr = roc_curve(labels,scores,drop_intermediate=False)
    fnr = 1.0 - tpr

    # === 2) EER (interpolazione lineare su FPR-FNR) ===
    diff = fpr - fnr
    cross_idx = np.where(np.sign(diff[:-1]) * np.sign(diff[1:]) <= 0)[0]

    if cross_idx.size > 0:
        i = int(cross_idx[0])
        fpr0, fpr1 = fpr[i],   fpr[i+1]
        fnr0, fnr1 = fnr[i],   fnr[i+1]
        t0,   t1   = thr[i],   thr[i+1]
        dfpr = fpr1 - fpr0
        dfnr = fnr1 - fnr0
        denom = (dfpr - dfnr)
        lam = 0.5 if denom == 0 else float(np.clip((fnr0 - fpr0) / denom, 0.0, 1.0))
        eer     = float(fpr0 + lam * dfpr)
        thr_eer = float(t0   + lam * (t1 - t0))
    else:
        # fallback: punto più vicino (nessun crossing)
        j = int(np.argmin(np.abs(diff)))
        eer     = float(0.5 * (fpr[j] + fnr[j]))
        thr_eer = float(thr[j])

    # === 3) AUC
    auc = roc_auc_score(labels, scores)

    # === 4) Plot ROC ===
    fig1, ax1 = plt.subplots(figsize=(6,5))
    RocCurveDisplay(fpr=fpr, tpr=tpr, roc_auc=auc, estimator_name="ROC").plot(ax=ax1)
    ax1.scatter([eer], [1.0 - eer], color="red", s=30, zorder=5, label=f"EER ≈ {eer:.3f}")
    ax1.legend()
    ax1.set_title("ROC Curve")
    fig1.tight_layout()
    roc_png = Path(out_dir, f"roc_{name}.png")
    fig1.savefig(roc_png, dpi=180)
    plt.close(fig1)

    # === 5) Plot DET ===
    eps = 1e-6
    x = norm.ppf(np.clip(fpr, eps, 1 - eps))
    y = norm.ppf(np.clip(fnr, eps, 1 - eps))
    fig2, ax2 = plt.subplots(figsize=(6,5))
    ax2.plot(x, y, label="DET")
    # Punto EER in scala probit
    eer_probit = norm.ppf(np.clip(eer, eps, 1 - eps))
    ax2.scatter(eer_probit, eer_probit, color="red", s=50, zorder=5, label=f"EER ≈ {eer:.3f}")
    ax2.set_xlabel("False Accept Rate (probit)")
    ax2.set_ylabel("False Reject Rate (probit)")
    ax2.set_title("DET Curve")
    ax2.grid(True, linestyle="--", alpha=0.7)
    ax2.legend()
    fig2.tight_layout()
    det_png = Path(out_dir, f"det_{name}.png")
    fig2.savefig(det_png, dpi=180)
    plt.close(fig2)

    # === 6) Salva threshold  ===
    out_thr_csv = Path(out_dir, f"thresholds_{name}.csv")
    save_threshold_table(out_thr_csv, thr, fpr, fnr, tpr)

    # === 7) Salva metrics.txt ===
    metrics_txt = Path(out_dir, f"metrics_{name}.txt")
    with open(metrics_txt, 'w', encoding='utf-8') as f:
        f.write(f"[{name.upper()}] AUC={auc:.3f}\n")
        f.write(f"[{name.upper()}] EER={eer*100:.2f}%  | thr_eer≈{thr_eer:.6f}\n")

    return {
        'auc': auc, 'eer': eer, 'thr_eer': thr_eer, 
        'paths': {
            'roc': str(roc_png),
            'det': str(det_png),
            'metrics': str(metrics_txt),
            'thresholds': str(out_thr_csv),
        }
    }

def main():
    ap = argparse.ArgumentParser(description="Plot ROC/DET e calcolo AUC/EER da CSV di score.")
    ap.add_argument('--csv-test', type=str, required=True, help="CSV con score della TEST (valutazione finale).")
    ap.add_argument('--out', type=str, required=True, help="Cartella di output.")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] TEST: carico {args.csv_test}")
    res_test = eval_set("test", args.csv_test, out_dir)
    print(f"[TEST] AUC={res_test['auc']:.3f}  EER={res_test['eer']*100:.2f}%  thr_eer≈{res_test['thr_eer']:.4f}")

    print(f"\nGrafici e tabelle salvati in: {out_dir}")


if __name__ == "__main__":
    main()