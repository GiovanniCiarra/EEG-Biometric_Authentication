# Divide le sessioni in train e validation set

import argparse, csv, random
from collections import defaultdict
from pathlib import Path

def parse_args():
    ap = argparse.ArgumentParser(
        description="Split casuale 80/20 per soggetto: genera due CSV con le stesse colonne dell'input."
    )
    ap.add_argument("--csv", required=True, help="CSV di input.")
    ap.add_argument("--out-train", required=True, help="CSV di output per il train.")
    ap.add_argument("--out-val", required=True, help="CSV di output per la val.")
    ap.add_argument("--ratio", type=float, default=0.8, help="Quota train per soggetto")
    ap.add_argument("--seed", type=int, default=42, help="Seed per lo shuffle")
    return ap.parse_args()

def main():
    args = parse_args()
    rng = random.Random(args.seed)

    in_path = Path(args.csv)
    with in_path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        if not fieldnames or "subject" not in fieldnames:
            raise ValueError("Il CSV deve contenere la colonna 'subject'.")

        # Raggruppa tutte le righe per soggetto
        by_subj = defaultdict(list)
        for row in reader:
            by_subj[row["subject"]].append(row)

    # Scrittori per i due CSV
    out_train = Path(args.out_train)
    out_val = Path(args.out_val)
    out_train.parent.mkdir(parents=True, exist_ok=True)
    out_val.parent.mkdir(parents=True, exist_ok=True)

    with out_train.open("w", newline="", encoding="utf-8") as f_tr, \
         out_val.open("w", newline="", encoding="utf-8") as f_va:
        w_tr = csv.DictWriter(f_tr, fieldnames=fieldnames)
        w_va = csv.DictWriter(f_va, fieldnames=fieldnames)
        w_tr.writeheader()
        w_va.writeheader()

        for subj in sorted(by_subj.keys()):
            rows = by_subj[subj][:]
            rng.shuffle(rows)
            n = len(rows)
            if n == 1:
                k = 1  # unica riga in train
            else:
                k = int(round(n * args.ratio))
                k = max(1, min(k, n - 1))  # evita split vuoti

            for r in rows[:k]:
                w_tr.writerow(r)
            for r in rows[k:]:
                w_va.writerow(r)

    print(f"Soggetti: {len(by_subj)} | Train: {out_train} | Val: {out_val}")

if __name__ == "__main__":
    main()
