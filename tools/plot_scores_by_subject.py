# Genera il grafico a dispersione degli scores, a partire dal file scores_test.csv e la soglia

import argparse
import sys
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from collections import OrderedDict

# Calcola FAR E FRR alla soglia thr
def compute_rates(scores_imp, scores_gen, thr):
    far = float(np.mean(scores_imp >= thr)) if scores_imp.size else float("nan")
    frr = float(np.mean(scores_gen <  thr)) if scores_gen.size else float("nan")
    return far, frr

# Ordina i soggetti numericamente
def numeric_sort_key(s: str):
    m = re.search(r'\d+', s)
    return (int(m.group()) if m else float('inf'), s)

def main():
    ap = argparse.ArgumentParser(
        description="Scatter score per soggetto (genuini vs impostori) con linea di soglia"
    )
    ap.add_argument("csv", help="CSV con colonne: score,is_genuine,subject")
    ap.add_argument("-t", type=float, required=True, help="Soglia decisionale")
    ap.add_argument("-o", default="scores_scatter_by_subject.png",
                    help="File immagine di output")
    ap.add_argument("--title", default=None, help="Titolo del grafico")
    ap.add_argument("--jitter", type=float, default=0.10, help="Ampiezza del jitter orizzontale")
    ap.add_argument("--per-subject", action="store_true",
                    help="Stampa FAR/FRR per soggetto alla soglia")
    args = ap.parse_args()

    # --- Carica CSV
    try:
        df = pd.read_csv(args.csv)
    except Exception as e:
        print(f"Errore lettura CSV: {e}", file=sys.stderr)
        sys.exit(1)

    # Controllo del csv
    required = {"score", "is_genuine", "subject"}
    if not required.issubset(df.columns):
        print(f"Il CSV deve avere le colonne: {', '.join(required)}", file=sys.stderr)
        sys.exit(1)

    # --- Pulizia tipi
    df = df[list(required)].dropna()
    df["score"] = pd.to_numeric(df["score"], errors="coerce")
    df["is_genuine"] = df["is_genuine"].astype(int)
    df = df.dropna()

    # Ordina i soggetti NUMERICAMENTE (es. s2 < s10)
    unique_subjects = sorted(
        map(str, df["subject"].unique()),
        key=numeric_sort_key
    )
    pos = {s:i for i, s in enumerate(unique_subjects)}  # mappa soggetto -> x

    # Costruisce asse X con jitter
    x_idx = df["subject"].astype(str).map(pos).to_numpy()
    rng = np.random.default_rng(42)
    x = x_idx + rng.normal(loc=0.0, scale=args.jitter, size=x_idx.shape)

    # Split
    is_gen = df["is_genuine"].to_numpy().astype(bool)
    scores = df["score"].to_numpy()

    thr = float(args.t)
    imp_scores = scores[~is_gen]
    gen_scores = scores[ is_gen]

    # FAR/FRR globali
    far, frr = compute_rates(imp_scores, gen_scores, thr)

    # --- Plot
    base_w = min(max(6, 0.35 * len(unique_subjects) + 2), 18)
    plt.figure(figsize=(base_w, 5))

    plt.scatter(x[~is_gen], scores[~is_gen], alpha=0.6, label=f"Impostori (n={imp_scores.size})")
    plt.scatter(x[ is_gen], scores[ is_gen], alpha=0.6, label=f"Genuini (n={gen_scores.size})")

    # Linea soglia 
    plt.axhline(thr, linestyle="--", linewidth=1.5, color="green",
                label=f"Soglia = {thr:.3f}")

    # Assi
    xticks = np.arange(len(unique_subjects))
    plt.xticks(xticks, unique_subjects, rotation=90)
    plt.xlim(-0.6, len(unique_subjects)-0.4)
    plt.ylabel("Score")
    plt.xlabel("subjects")
    if args.title:
        plt.title(args.title)

    leg_title = f"FAR={far*100:.2f}%  FRR={frr*100:.2f}%"
    plt.legend(loc="lower right", title=leg_title)
    plt.grid(True, axis="y", linestyle=":", alpha=0.5)
    plt.tight_layout()
    plt.savefig(args.o, dpi=200)
    print(f"Salvato: {args.o}")
    print(f"Globale @ soglia {thr:.3f}: FAR={far*100:.2f}%  FRR={frr*100:.2f}%")
 
    # Stampa metriche per soggetto
    if args.per_subject:
        rows = []
        for s in unique_subjects:
            m = (df["subject"].astype(str) == s).to_numpy()
            imp_s = df.loc[m & (df["is_genuine"]==0), "score"].to_numpy()
            gen_s = df.loc[m & (df["is_genuine"]==1), "score"].to_numpy()
            far_s, frr_s = compute_rates(imp_s, gen_s, thr)
            rows.append({"subject": s, "FAR": far_s, "FRR": frr_s,
                         "n_imp": imp_s.size, "n_gen": gen_s.size})
        per_subj = pd.DataFrame(rows)
        print("\nMetriche per soggetto @ soglia {:.3f}".format(thr))
        if not per_subj.empty:
            out = per_subj.assign(
                FAR=(per_subj["FAR"]*100).round(2),
                FRR=(per_subj["FRR"]*100).round(2)
            ).sort_values(["FRR","FAR","subject"])
            print(out.to_string(index=False))
        else:
            print("(nessun dato per soggetto)")

if __name__ == "__main__":
    main()
