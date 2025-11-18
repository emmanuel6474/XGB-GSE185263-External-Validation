from pathlib import Path
import gzip
import re
import time
import warnings
import pickle
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm.auto import tqdm

import requests
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_auc_score,
    roc_curve,
    confusion_matrix,
    balanced_accuracy_score,
    matthews_corrcoef,
)
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

# --------------------------------------------------------------------
# Global settings
# --------------------------------------------------------------------
RNG = 42
THREADS = 8
THR_BASE = 0.10  # primary clinical threshold as in the paper
OUTDIR = Path("figures_validation")
OUTDIR.mkdir(exist_ok=True)

# --------------------------------------------------------------------
# Top genes list (ordered) – used for Top-12 ... Top-4 signatures
# --------------------------------------------------------------------
TOP_GENES = [
    "LRRN1", "RPS27P3", "G0S2", "SLC39A8", "MROH6", "DDX11L10",
    "FAM83A", "SNCA", "SMPDL3A", "FAM177B", "TK1", "CCL5",
]

# --------------------------------------------------------------------
# XGBoost hyperparameters (same everywhere)
# --------------------------------------------------------------------
XGB_PARAMS = dict(
    n_estimators=690,
    max_depth=9,
    learning_rate=0.25,
    subsample=0.8,
    colsample_bytree=0.8,
    objective="binary:logistic",
    eval_metric="logloss",
    n_jobs=THREADS,
    random_state=RNG,
)

# --------------------------------------------------------------------
# Generic utilities
# --------------------------------------------------------------------
def download_file(url: str, dest: Path, desc: str = "") -> Path:
    """
    Download a file from URL only if it does not already exist.
    """
    dest = Path(dest)
    if dest.exists():
        return dest

    headers = {"User-Agent": "Mozilla/5.0"}
    print(f"Downloading {desc or dest.name} from\n  {url}")
    for attempt in range(3):
        try:
            with requests.get(url, stream=True, timeout=120, headers=headers) as r:
                r.raise_for_status()
                total = int(r.headers.get("Content-Length", 0))
                with open(dest, "wb") as f, tqdm(
                    total=total,
                    unit="B",
                    unit_scale=True,
                    unit_divisor=1024,
                    desc=dest.name,
                ) as bar:
                    for chunk in r.iter_content(8192):
                        if not chunk:
                            continue
                        f.write(chunk)
                        bar.update(len(chunk))
            break
        except Exception as e:
            print(f"  Attempt {attempt + 1} failed ({e}), retrying...")
            time.sleep(3)
    else:
        raise RuntimeError(f"Unable to download {url}")
    return dest


def evaluate_binary(y_true, proba, thr, label=""):
    """
    Compute and print threshold-based metrics at a fixed threshold.
    Used for INTERNAL splits only.
    """
    fpr, tpr, _ = roc_curve(y_true, proba)
    auc = roc_auc_score(y_true, proba)

    pred = (proba >= thr).astype(int)
    cm = confusion_matrix(y_true, pred)
    tn, fp, fn, tp = cm.ravel()

    acc = (tp + tn) / cm.sum()
    bacc = balanced_accuracy_score(y_true, pred)
    mcc = matthews_corrcoef(y_true, pred)
    sens = tp / (tp + fn) if (tp + fn) > 0 else np.nan
    spec = tn / (tn + fp) if (tn + fp) > 0 else np.nan

    print(f"\n=== Metrics – {label} ===")
    print(f"thr      : {thr:.3f}")
    print(f"AUC      : {auc:.3f}")
    print(f"Accuracy : {acc:.3f}")
    print(f"BAcc     : {bacc:.3f}")
    print(f"MCC      : {mcc:.3f}")
    print(f"Sens     : {sens:.3f}")
    print(f"Spec     : {spec:.3f}")
    print("Confusion matrix:")
    print(cm)

    return {
        "fpr": fpr,
        "tpr": tpr,
        "auc": auc,
        "cm": cm,
        "acc": acc,
        "bacc": bacc,
        "mcc": mcc,
        "sens": sens,
        "spec": spec,
        "thr": thr,
    }


def plot_roc(fpr, tpr, auc, title, fname):
    plt.figure(figsize=(4, 4))
    plt.plot(fpr, tpr, lw=2, label=f"AUC = {auc:.3f}")
    plt.plot([0, 1], [0, 1], "--", color="grey")
    plt.xlabel("FPR")
    plt.ylabel("TPR")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTDIR / fname, dpi=300)
    plt.close()


def plot_confmat(cm, title, fname):
    plt.figure(figsize=(3.5, 3.5))
    plt.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            v = cm[i, j]
            plt.text(
                j,
                i,
                v,
                ha="center",
                va="center",
                color="white" if v > cm.max() / 2 else "black",
            )
    plt.xticks([0, 1], ["Low\n(pred)", "High\n(pred)"])
    plt.yticks([0, 1], ["Low\n(true)", "High\n(true)"])
    plt.title(title)
    plt.tight_layout()
    plt.savefig(OUTDIR / fname, dpi=300)
    plt.close()


def save_model_artifacts(
    model,
    train_genes,
    model_tag,
):
    """
    Save model and training genes for later use.
    The threshold THR_BASE is fixed by design (not stored per-model).
    """
    path_model = f"xgb_{model_tag}.pkl"
    path_genes = f"train_genes_{model_tag}.json"

    print(f"\n[Saving model artifacts for {model_tag}]")
    with open(path_model, "wb") as f:
        pickle.dump(model, f)
    with open(path_genes, "w") as f:
        json.dump(train_genes, f)
    print("✓ Model saved to", path_model)


# --------------------------------------------------------------------
# Ensembl → symbol mapping helper (cached) – used for 185263 & 194331
# --------------------------------------------------------------------
def map_ensembl_to_symbol(ids):
    """
    Use mygene.info to map Ensembl IDs (ENS*) to official gene symbols.
    """
    endpoint = "https://mygene.info/v3/query"
    mapping = {}
    ids = list(map(str, ids))
    for i in range(0, len(ids), 1000):
        chunk = ids[i: i + 1000]
        q = {
            "scopes": "ensembl.gene,ensembl.transcript,ensembl.protein",
            "fields": "symbol",
            "species": "human",
            "size": len(chunk),
            "q": ",".join(chunk),
        }
        r = requests.post(endpoint, data=q, timeout=40)
        if r.status_code == 200:
            for hit in r.json():
                if "symbol" in hit:
                    mapping[hit["query"]] = hit["symbol"]
        time.sleep(1)
    return mapping


# --------------------------------------------------------------------
# GSE185263 – training cohort
# --------------------------------------------------------------------
BASE_SERIES_185 = (
    "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE185nnn/GSE185263/matrix/{}"
).format
BASE_SUPPL_185 = (
    "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE185nnn/GSE185263/suppl/{}"
).format

FILES_185 = {
    "series": "GSE185263_series_matrix.txt.gz",
    "counts": "GSE185263_raw_counts.csv.gz",
}


def fetch_185(name: str, series=True) -> Path:
    path = Path(name)
    if path.exists():
        return path
    url = BASE_SERIES_185(name) if series else BASE_SUPPL_185(name)
    return download_file(url, path, desc=name)


def load_gse185263_expr_all():
    """
    Load GSE185263, filter SOFA ≥5 vs ≤1, normalize counts to log2 CPM,
    and map Ensembl→symbol (cached).
    Returns:
        expr: samples x genes (symbols)
        y   : binary labels (1 = SOFA ≥5, 0 = SOFA ≤1)
    """
    # download
    series_path = fetch_185(FILES_185["series"], series=True)
    counts_path = fetch_185(FILES_185["counts"], series=False)

    # parse SOFA from series matrix
    with gzip.open(series_path, "rt", encoding="utf-8", errors="ignore") as fh:
        header = []
        for line in fh:
            header.append(line.rstrip("\n"))
            if line.startswith("!series_matrix_table_begin"):
                break

    sample_ids = [
        t.strip('"')
        for t in next(l for l in header if l.startswith("!Sample_title")).split("\t")[1:]
    ]

    sofa_line = next(
        l
        for l in header
        if l.startswith("!Sample_characteristics_ch1")
        and "sofa 24h post admisssion" in l.lower()
    )

    sofa_vals = [
        int(m.group(1)) if (m := re.search(r":\s*([0-9]+)", c)) else None
        for c in sofa_line.split("\t")[1:]
    ]

    idx_high = [i for i, v in enumerate(sofa_vals) if v is not None and v >= 5]
    idx_low = [i for i, v in enumerate(sofa_vals) if v is not None and v <= 1]

    selected_ids = [sample_ids[i] for i in idx_high + idx_low]
    y = np.array([1] * len(idx_high) + [0] * len(idx_low))

    print(f"GSE185263 – High (SOFA ≥5): {len(idx_high)}   Low (SOFA ≤1): {len(idx_low)}")

    # counts
    with gzip.open(counts_path, "rt") as fh:
        counts = pd.read_csv(fh, index_col=0)

    counts = counts.loc[:, selected_ids]
    counts = counts.loc[:, counts.sum() >= 10]

    expr = np.log2((counts / counts.sum()) * 1e6 + 1).T.astype(np.float32)
    # expr: samples x (Ensembl IDs or symbols)

    # Ensembl → symbol mapping with caching
    ens_cols = [c for c in expr.columns if c.startswith(("ENS", "ENSG", "ENST", "ENSP"))]
    if ens_cols:
        map_path = Path("GSE185263_ensembl_to_symbol_mapping.json")
        if map_path.exists():
            print("Loading cached Ensembl→symbol mapping for GSE185263")
            with open(map_path, "r") as f:
                mapping = json.load(f)
        else:
            print("Mapping Ensembl IDs to symbols via mygene.info (once)...")
            mapping = map_ensembl_to_symbol(ens_cols)
            with open(map_path, "w") as f:
                json.dump(mapping, f)

        expr = expr.rename(columns=mapping)
        # collapse duplicated symbols by mean
        expr_t = expr.T
        expr_t = expr_t.groupby(expr_t.index).mean()
        expr = expr_t.T

    return expr, y


# --------------------------------------------------------------------
# GSE57065 – septic shock 24h vs healthy volunteers
# --------------------------------------------------------------------
def download_gse57065_series():
    url = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE57nnn/GSE57065/matrix/GSE57065_series_matrix.txt.gz"
    dest = Path("GSE57065_series_matrix.txt.gz")
    return download_file(url, dest, desc="GSE57065 series matrix")


def download_gpl570_annotation():
    """
    Download the GPL570 annotation table from GEO.
    """
    url = "https://ftp.ncbi.nlm.nih.gov/geo/platforms/GPLnnn/GPL570/annot/GPL570.annot.gz"
    dest = Path("GPL570.annot.gz")
    return download_file(url, dest, desc="GPL570 annotation")


def load_gse57065_expr_for_genes(train_genes):
    """
    Prepare expression matrix for GSE57065 projected onto `train_genes`.

    Labels:
        H24*      → 1 (septic shock 24h)
        HV*       → 0 (healthy volunteers)
    """
    import io as _io
    import gzip as _gzip

    series_txt = Path("GSE57065_series_matrix.txt")
    series_gz = Path("GSE57065_series_matrix.txt.gz")

    if series_txt.exists():
        print("\nReading GSE57065_series_matrix.txt (plain text)")
        with series_txt.open("r", encoding="utf-8", errors="ignore") as f:
            raw = f.read().splitlines()
    else:
        if not series_gz.exists():
            series_gz = download_gse57065_series()
        print("\nReading GSE57065_series_matrix.txt.gz")
        with _gzip.open(series_gz, "rt", encoding="utf-8", errors="ignore") as f:
            raw = f.read().splitlines()

    # expression table
    i1 = raw.index("!series_matrix_table_begin") + 1
    i2 = raw.index("!series_matrix_table_end")
    table = "\n".join(raw[i1:i2])

    df = pd.read_csv(_io.StringIO(table), sep="\t")
    df = df.set_index("ID_REF")
    expr = df.apply(pd.to_numeric, errors="coerce")
    expr = np.log2(expr + 1.0)

    # labels from titles
    titles_line = next(l for l in raw if l.startswith("!Sample_title"))
    titles = [t.strip('"') for t in titles_line.split("\t")[1:]]

    acc_line = next(l for l in raw if l.startswith("!Sample_geo_accession"))
    gsm_list = [g.strip('"') for g in acc_line.split("\t")[1:]]

    assert len(titles) == len(gsm_list)

    gsm_to_label = {}
    for title, gsm in zip(titles, gsm_list):
        T = title.upper()
        if "H24" in T:
            gsm_to_label[gsm] = 1
        elif "HV" in T:
            gsm_to_label[gsm] = 0

    print(
        f"GSE57065 – derived labels: {len(gsm_to_label)} "
        f"(shock24h={sum(gsm_to_label.values())}, "
        f"HV={len(gsm_to_label) - sum(gsm_to_label.values())})"
    )

    # align expression and labels
    common = [gsm for gsm in expr.columns if gsm in gsm_to_label]
    if not common:
        raise RuntimeError("No GSM in the expression table found in the labels.")

    expr2 = expr[common]
    y = np.array([gsm_to_label[g] for g in common])

    # GPL570 annotation: probe → gene symbol
    annot_gz = Path("GPL570.annot.gz")
    if not annot_gz.exists():
        annot_gz = download_gpl570_annotation()

    with gzip.open(annot_gz, "rt", encoding="utf-8", errors="ignore") as fh:
        lines = fh.readlines()

    try:
        a1 = lines.index("!platform_table_begin\n") + 1
    except ValueError:
        a1 = lines.index("!platform_table_begin") + 1

    try:
        a2 = lines.index("!platform_table_end\n")
    except ValueError:
        a2 = len(lines)

    table_annot = "".join(lines[a1:a2])
    annot = pd.read_csv(_io.StringIO(table_annot), sep="\t", dtype=str)

    if "ID" not in annot.columns or "Gene symbol" not in annot.columns:
        raise RuntimeError("GPL570 annotation: columns 'ID' or 'Gene symbol' not found.")

    probe2gene = dict(zip(annot["ID"], annot["Gene symbol"]))

    # projection onto train_genes
    data = {}
    for g in train_genes:
        probes = [p for p, sym in probe2gene.items() if sym == g]
        if not probes:
            # gene not represented on the array
            data[g] = np.zeros(len(common))
            continue

        vals = []
        for pr in probes:
            if pr in expr2.index:
                vals.append(expr2.loc[pr].values)

        if not vals:
            data[g] = np.zeros(len(common))
        else:
            data[g] = np.vstack(vals).mean(axis=0)

    X = pd.DataFrame(data, index=common).astype(np.float32)
    print(f"GSE57065 – samples used: {X.shape[0]} (shock24h vs HV)")
    return X, y


# --------------------------------------------------------------------
# GSE194331 – pancreatitis (HC/PANNE vs PANSEP) with mapping cache
# --------------------------------------------------------------------
def load_gse194331_expr_for_genes(train_genes):
    """
    Prepare expression matrix for GSE194331 projected onto `train_genes`.

    Labels:
        PANSEP      -> 1
        HC-/HC_/PANNE -> 0
    """
    dest = Path("GSE194331_HC_PAN_PANSEP_counts.txt.gz")
    url1 = "https://www.ncbi.nlm.nih.gov/geo/download/?acc=GSE194331&format=file&file=GSE194331_HC_PAN_PANSEP_counts.txt.gz"
    url2 = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE194nnn/GSE194331/suppl/GSE194331_HC_PAN_PANSEP_counts.txt.gz"

    try:
        download_file(url1, dest, desc="GSE194331 counts")
    except Exception:
        download_file(url2, dest, desc="GSE194331 counts (FTP fallback)")

    df = pd.read_csv(dest, sep="\t")
    gene_col = df.columns[0]
    gene_ids = df[gene_col].astype(str)
    counts = df.iloc[:, 1:].astype(float)

    sample_names = counts.columns.astype(str)
    used_cols = []
    y = []
    for s in sample_names:
        if s.startswith("PANSEP"):
            used_cols.append(s)
            y.append(1)
        elif s.startswith("HC-") or s.startswith("HC_") or s.startswith("PANNE"):
            used_cols.append(s)
            y.append(0)
        else:
            # PANWES etc. → ignore
            pass

    counts = counts[used_cols]
    y = np.array(y)

    cpm = (counts / counts.sum(axis=0)) * 1e6
    expr = np.log2(cpm + 1.0)
    expr.index = gene_ids  # Ensembl IDs

    # Ensembl → symbol mapping with caching
    ens_all = list(expr.index.unique())
    map_path = Path("GSE194331_ensembl_to_symbol_mapping.json")
    if map_path.exists():
        print("Loading cached Ensembl→symbol mapping for GSE194331")
        with open(map_path, "r") as f:
            mapping = json.load(f)
    else:
        print("Mapping Ensembl IDs to symbols for GSE194331 via mygene.info (once)...")
        mapping = map_ensembl_to_symbol(ens_all)
        with open(map_path, "w") as f:
            json.dump(mapping, f)

    expr = expr.rename(index=mapping)
    # collapse duplicated symbols by mean
    expr_sym = expr.groupby(expr.index).mean()

    # projection onto train_genes
    present = [g for g in train_genes if g in expr_sym.index]
    missing = [g for g in train_genes if g not in expr_sym.index]

    if missing:
        print(f"[GSE194331] Genes missing vs training model: {len(missing)}")

    X = expr_sym.loc[present].T  # samples x present genes
    X = X.reindex(columns=train_genes, fill_value=0.0).astype(np.float32)

    print(
        f"GSE194331 – samples used: {X.shape[0]} "
        f"(HC/PANNE vs PANSEP; features={X.shape[1]})"
    )
    return X, y


# --------------------------------------------------------------------
# External validation: print AUC only (ROC/confmat saved to files)
# --------------------------------------------------------------------
def evaluate_external_auc(model, train_genes, signature_name, model_tag):
    print(f"\n=== External validation for {signature_name} ===")

    # ---- GSE194331 (pancreatitis) ----
    try:
        X194, y194 = load_gse194331_expr_for_genes(train_genes)
        proba194 = model.predict_proba(X194)[:, 1]

        fpr194, tpr194, _ = roc_curve(y194, proba194)
        auc194 = roc_auc_score(y194, proba194)
        print(f"GSE194331 – AUC ({signature_name}): {auc194:.3f}")

        # Confusion matrix for plots only (threshold = THR_BASE)
        pred194 = (proba194 >= THR_BASE).astype(int)
        cm194 = confusion_matrix(y194, pred194)

        plot_roc(
            fpr194,
            tpr194,
            auc194,
            f"ROC – {signature_name} external (GSE194331)",
            f"roc_{model_tag}_external_gse194331.png",
        )
        plot_confmat(
            cm194,
            f"Confusion Matrix – {signature_name} external GSE194331 (thr={THR_BASE:.2f})",
            f"confmat_{model_tag}_external_gse194331.png",
        )
    except Exception as e:
        print("\n[ERROR] GSE194331 external validation failed:")
        print(" ", e)

    # ---- GSE57065 (septic shock 24h vs HV) ----
    try:
        X570, y570 = load_gse57065_expr_for_genes(train_genes)
        proba570 = model.predict_proba(X570)[:, 1]

        fpr570, tpr570, _ = roc_curve(y570, proba570)
        auc570 = roc_auc_score(y570, proba570)
        print(f"GSE57065 – AUC ({signature_name}): {auc570:.3f}")

        pred570 = (proba570 >= THR_BASE).astype(int)
        cm570 = confusion_matrix(y570, pred570)

        plot_roc(
            fpr570,
            tpr570,
            auc570,
            f"ROC – {signature_name} external (GSE57065)",
            f"roc_{model_tag}_external_gse57065.png",
        )
        plot_confmat(
            cm570,
            f"Confusion Matrix – {signature_name} external GSE57065 (thr={THR_BASE:.2f})",
            f"confmat_{model_tag}_external_gse57065.png",
        )
    except Exception as e:
        print("\n[ERROR] GSE57065 external validation failed:")
        print(" ", e)


# --------------------------------------------------------------------
# Training + internal evaluation for a given signature
# --------------------------------------------------------------------
def train_and_evaluate_signature(
    expr185,
    y185,
    gene_list,
    train_idx,
    test_idx,
    signature_name,
    model_tag,
):
    """
    Train and evaluate a signature using the SAME 75/25 split indices
    (train_idx/test_idx) for all models.

    - expr185: full expression matrix (samples x genes)
    - y185: labels for GSE185263
    - gene_list: list of gene symbols used as features
    """
    # project onto this gene set
    X = expr185[gene_list].astype(np.float32)

    X_tr = X.iloc[train_idx]
    X_te = X.iloc[test_idx]
    y_tr = y185[train_idx]
    y_te = y185[test_idx]

    print(
        f"\n[{signature_name}] Internal 75/25 split: "
        f"train={X_tr.shape[0]}, test={X_te.shape[0]}, genes={len(gene_list)}"
    )

    model = XGBClassifier(**XGB_PARAMS)
    model.fit(X_tr, y_tr)

    proba_te = model.predict_proba(X_te)[:, 1]

    metrics_int = evaluate_binary(
        y_te,
        proba_te,
        thr=THR_BASE,
        label=f"{signature_name} – internal (thr={THR_BASE:.2f})",
    )

    plot_roc(
        metrics_int["fpr"],
        metrics_int["tpr"],
        metrics_int["auc"],
        f"ROC – {signature_name} internal",
        f"roc_{model_tag}_internal.png",
    )
    plot_confmat(
        metrics_int["cm"],
        f"Confusion Matrix – {signature_name} internal (thr={THR_BASE:.2f})",
        f"confmat_{model_tag}_internal_thr010.png",
    )

    # Save model and run external validation (AUC only)
    save_model_artifacts(model, gene_list, model_tag)
    evaluate_external_auc(model, gene_list, signature_name, model_tag)


# --------------------------------------------------------------------
# MAIN
# --------------------------------------------------------------------
def main():
    # Load training data (GSE185263) with cached mapping
    expr185, y185 = load_gse185263_expr_all()
    print(
        f"GSE185263 expression matrix: "
        f"{expr185.shape[0]} samples x {expr185.shape[1]} genes"
    )

    # Single 75/25 stratified split, fixed seed, reused for all models
    all_idx = np.arange(len(y185))
    train_idx, test_idx = train_test_split(
        all_idx,
        test_size=0.25,
        stratify=y185,
        random_state=RNG,
    )

    # ------------------------------------------------------------
    # 1. ORIGINAL SCENARIO: 1,000 most variable genes
    # ------------------------------------------------------------
    print("\n================ Full 1000-gene model (original scenario) ================")
    var185 = expr185.var(axis=0)
    top1000_genes = var185.sort_values(ascending=False).head(1000).index.tolist()

    print(f"Using top 1000 most variable genes (n={len(top1000_genes)})")

    train_and_evaluate_signature(
        expr185=expr185,
        y185=y185,
        gene_list=top1000_genes,
        train_idx=train_idx,
        test_idx=test_idx,
        signature_name="Full-1000-genes",
        model_tag="full1000",
    )

    # ------------------------------------------------------------
    # 2. TOP-N SIGNATURES (Top-12 down to Top-4)
    # ------------------------------------------------------------
    max_top = len(TOP_GENES)
    for n in range(max_top, 3, -1):
        candidate_genes = TOP_GENES[:n]
        present_genes = [g for g in candidate_genes if g in expr185.columns]

        if len(present_genes) < n:
            print(
                f"\n[WARNING] Top-{n}: only {len(present_genes)}/{n} genes "
                f"found in GSE185263, using present genes only."
            )

        if len(present_genes) < 4:
            print(f"[WARNING] Top-{n}: fewer than 4 genes present, skipping.")
            continue

        top_name = f"Top-{n}"
        model_tag = f"top{n}"

        print(f"\n================ {top_name} (genes used: {present_genes}) ================")

        train_and_evaluate_signature(
            expr185=expr185,
            y185=y185,
            gene_list=present_genes,
            train_idx=train_idx,
            test_idx=test_idx,
            signature_name=top_name,
            model_tag=model_tag,
        )

    print("\nAll done. Figures saved in:", OUTDIR.resolve())


if __name__ == "__main__":
    main()
