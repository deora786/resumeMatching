"""
main.py — Resume Matching Engine · CLI Entry Point
===================================================

TWO MODES:

  1. EVALUATION MODE  — you have a labeled golden set, want to measure accuracy
  2. MATCHING MODE    — you have real resumes and want to find the best candidates

────────────────────────────────────────────────────────────────────────────────
MODE 1 · EVALUATION  (measure how well the engine ranks resumes)
────────────────────────────────────────────────────────────────────────────────

  Built-in synthetic dataset (no flags needed):
    python main.py

  Your own files + a labels CSV for metrics:
    python main.py --jd job.txt --resumes ./resumes/ --labels labels.csv

  labels.csv format (one row per resume file, header required):
    id,label
    alice_chen,1.0
    bob_martinez,0.0
    carol_singh,0.5

    id    = filename without extension  (must match file in --resumes dir)
    label = 1.0 (Good)  |  0.5 (Partial)  |  0.0 (Poor)

────────────────────────────────────────────────────────────────────────────────
MODE 2 · MATCHING  (find best candidates for a real job)
────────────────────────────────────────────────────────────────────────────────

  python main.py --jd job.txt --resumes ./resumes/ --threshold 0.4

  --threshold N   Only show candidates scoring at or above N (0.0–1.0).
                  Candidates below the threshold are still scored but marked
                  as filtered and excluded from the output by default.
                  Use --show-all to see every candidate regardless.

────────────────────────────────────────────────────────────────────────────────
SUPPORTED FILE FORMATS
────────────────────────────────────────────────────────────────────────────────

  --jd FILE        .txt  (plain text)
  --resumes DIR    .txt  (plain text, one file per candidate)
                   .pdf  (text-based PDFs; requires: pip install pdfplumber)

  The resume filename stem becomes the candidate ID in results.
  Example: resumes/alice_chen.pdf  →  id = "alice_chen"

────────────────────────────────────────────────────────────────────────────────
ALL FLAGS
────────────────────────────────────────────────────────────────────────────────

  --jd FILE            Job description file (.txt)
  --resumes DIR        Directory of resume files (.txt or .pdf)
  --labels FILE        CSV of ground-truth labels for evaluation metrics
  --threshold N        Matching mode: only show candidates scoring >= N
  --show-all           Show all candidates even if below threshold
  --top N              Show only top N results (applied after threshold)
  --output FILE        Save full results to JSON
  --export-html-data   Write last_run.json for demo.html
  --no-color           Disable ANSI colour output (for CI / log files)
"""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.matcher import (
    ResumeScorer,
    SEMANTIC_WEIGHT, KEYWORD_WEIGHT,
    BM25_K1, BM25_B, SBERT_MODEL,
    _SBERT_AVAILABLE, _BM25_AVAILABLE,
)
from evaluation.evaluate import (
    JOB_DESCRIPTION as BUILTIN_JD,
    RESUMES         as BUILTIN_RESUMES,
    GROUND_TRUTH    as BUILTIN_GT,
    ndcg,
    precision_at_k,
    kendall_tau,
)

# ── ANSI helpers ──────────────────────────────────────────────────────────────
_USE_COLOR = True

def _c(text, code):
    return "\033[" + code + "m" + str(text) + "\033[0m" if _USE_COLOR else str(text)

def bold(t):   return _c(t, "1")
def green(t):  return _c(t, "32")
def yellow(t): return _c(t, "33")
def red(t):    return _c(t, "31")
def cyan(t):   return _c(t, "36")
def dim(t):    return _c(t, "2")


# ── File loaders ──────────────────────────────────────────────────────────────

def _load_txt(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _load_pdf(path: Path) -> str:
    try:
        import pdfplumber
        with pdfplumber.open(path) as pdf:
            return "\n".join(
                page.extract_text() or "" for page in pdf.pages
            ).strip()
    except ImportError:
        sys.exit(
            "[error] PDF support requires pdfplumber.\n"
            "        Install with:  pip install pdfplumber"
        )


def _load_jd(path: str) -> str:
    p = Path(path)
    if not p.exists():
        sys.exit("[error] JD file not found: " + str(p))
    if p.suffix.lower() == ".pdf":
        return _load_pdf(p)
    return _load_txt(p)


def _load_resumes_dir(directory: str) -> dict:
    """
    Load all .txt and .pdf resume files from a directory.
    Returns {filename_stem: text_content}.
    One file = one candidate.
    """
    d = Path(directory)
    if not d.is_dir():
        sys.exit("[error] Resumes path is not a directory: " + str(d))

    resumes = {}
    for p in sorted(d.iterdir()):
        if p.suffix.lower() == ".txt":
            resumes[p.stem] = _load_txt(p)
        elif p.suffix.lower() == ".pdf":
            resumes[p.stem] = _load_pdf(p)

    if not resumes:
        sys.exit(
            "[error] No .txt or .pdf resume files found in: " + str(d) + "\n"
            "        Each resume must be a separate file.\n"
            "        Supported formats: .txt, .pdf"
        )
    return resumes


def _load_labels(path: str) -> dict:
    """
    Load a ground-truth labels CSV for evaluation.

    Expected format (header required):
        id,label
        alice_chen,1.0
        bob_martinez,0.0
        carol_singh,0.5

    id    = resume filename without extension
    label = 1.0 (Good Match)  |  0.5 (Partial Match)  |  0.0 (Poor Match)
    """
    p = Path(path)
    if not p.exists():
        sys.exit("[error] Labels file not found: " + str(p))

    labels = {}
    with open(p, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None or "id" not in reader.fieldnames or "label" not in reader.fieldnames:
            sys.exit(
                "[error] labels.csv must have columns: id, label\n"
                "        Example:\n"
                "          id,label\n"
                "          alice_chen,1.0\n"
                "          bob_martinez,0.0"
            )
        for row in reader:
            try:
                labels[row["id"].strip()] = float(row["label"].strip())
            except ValueError:
                sys.exit("[error] label value must be a number (0.0 / 0.5 / 1.0), got: " + row["label"])
    if not labels:
        sys.exit("[error] Labels file is empty: " + path)
    return labels


# ── Scorer metadata ───────────────────────────────────────────────────────────

def scorer_meta() -> dict:
    if _SBERT_AVAILABLE:
        return {
            "tier":        1,
            "name":        "Sentence Transformers",
            "model":       SBERT_MODEL,
            "library":     "sentence-transformers",
            "description": "Dense semantic bi-encoder — understands synonyms and context.",
        }
    if _BM25_AVAILABLE:
        return {
            "tier":        2,
            "name":        "BM25Okapi",
            "model":       "BM25Okapi (k1=" + str(BM25_K1) + ", b=" + str(BM25_B) + ")",
            "library":     "rank-bm25",
            "description": "Lexical scorer with term saturation and length normalisation.",
        }
    return {
        "tier":        3,
        "name":        "sklearn TF-IDF",
        "model":       "TfidfVectorizer (ngram=1-2, sublinear_tf=True)",
        "library":     "scikit-learn",
        "description": "Sparse lexical baseline with bigrams and stop-word removal.",
    }


# ── Print helpers ─────────────────────────────────────────────────────────────

def _gt_label(v):
    if v >= 0.75: return "✅ Good"
    if v >= 0.25: return "🟡 Partial"
    return               "❌ Poor"

def _match_label(score):
    if score >= 0.45: return green("Good match   ")
    if score >= 0.22: return yellow("Partial match")
    return                   red("Poor match   ")


def print_header(meta, jd_preview, mode):
    tier_color = {1: green, 2: cyan, 3: yellow}.get(meta["tier"], dim)
    tier_label = "Tier " + str(meta["tier"]) + " — " + meta["name"]
    mode_str   = green("MATCHING") if mode == "matching" else cyan("EVALUATION")
    print()
    print("=" * 72)
    print(bold("  RESUME MATCHING ENGINE") + "  ·  mode: " + mode_str)
    print("=" * 72)
    print("  " + bold("Scorer tier") + " : " + tier_color(tier_label))
    print("  " + bold("Model      ") + " : " + meta["model"])
    print("  " + bold("Blend      ") + " : " + str(SEMANTIC_WEIGHT) + "× primary  +  " + str(KEYWORD_WEIGHT) + "× keyword")
    print("  " + bold("JD preview ") + " : " + jd_preview[:80].strip() + "…")
    print("=" * 72)


def print_results_table(results, ground_truth, threshold, show_all, top_n):
    """
    In MATCHING mode  (threshold set):  show only candidates at or above threshold.
    In EVALUATION mode (ground_truth):  show all with GT label column.
    """
    has_gt      = bool(ground_truth)
    has_thresh  = threshold is not None

    # Apply threshold filter
    if has_thresh and not show_all:
        display = [r for r in results if r["final_score"] >= threshold]
        filtered = len(results) - len(display)
    else:
        display  = results
        filtered = 0

    # Apply top-N
    if top_n:
        display = display[:top_n]

    if has_thresh and not display:
        print("\n  " + yellow("No candidates scored above threshold " + str(threshold)))
        print("  " + dim("Try lowering --threshold or use --show-all to see all results."))
        return

    col_w = 84 if has_gt else 72
    hdr = "{:<4} {:<22} {:>7}  {:>8}  {:>8}  {:<14}".format(
        "#", "Candidate", "Score", "Primary", "Keyword", "Match"
    )
    if has_gt:
        hdr += "  GT"
    print("\n" + bold(hdr))
    print(dim("─" * col_w))

    for i, r in enumerate(display, 1):
        gt_val    = ground_truth.get(r["id"])
        score_str = "{:.4f}".format(r["final_score"])
        row = "{:<4} {:<22} {:>7}  {:>8.4f}  {:>8.4f}  {}".format(
            i, r["id"], bold(score_str),
            r["primary_score"], r["keyword_coverage"],
            _match_label(r["final_score"]),
        )
        if gt_val is not None:
            row += "  " + _gt_label(gt_val)
        print(row)

    if filtered:
        print(dim("\n  … " + str(filtered) + " candidate(s) below threshold " +
                  str(threshold) + " not shown  (use --show-all to display them)"))


def print_metrics(results, ground_truth):
    if not ground_truth:
        return None
    scores_by_id = {r["id"]: r["final_score"] for r in results}
    ndcg_val = ndcg(scores_by_id, ground_truth)
    kt_val   = kendall_tau(results, ground_truth)
    p1       = precision_at_k(results, ground_truth, k=1)
    p3       = precision_at_k(results, ground_truth, k=3)

    labeled   = sum(1 for r in results if r["id"] in ground_truth)
    unlabeled = len(results) - labeled
    if unlabeled:
        print("\n  " + yellow("Note: " + str(unlabeled) + " resume(s) not in labels.csv — excluded from metrics."))

    print("\n" + bold("📊 Evaluation Metrics"))
    print(dim("─" * 40))
    print("  nDCG@all     " + bold("{:.4f}".format(ndcg_val)) + "   (1.0 = perfect ranking)")
    print("  Kendall τ    " + bold("{:.4f}".format(kt_val))   + "   (1.0 = perfect concordance)")
    print("  Precision@1  " + bold("{:.4f}".format(p1)))
    print("  Precision@3  " + bold("{:.4f}".format(p3)))
    return {"ndcg": ndcg_val, "kendall_tau": kt_val, "precision_at_1": p1, "precision_at_3": p3}


def print_breakdown(results, ground_truth, threshold, show_all, top_n):
    if threshold is not None and not show_all:
        display = [r for r in results if r["final_score"] >= threshold]
    else:
        display = results
    if top_n:
        display = display[:top_n]

    print("\n" + bold("📝 Score Breakdown"))
    print(dim("─" * 50))
    for r in display:
        gt_val = ground_truth.get(r["id"])
        gt_str = ("  " + _gt_label(gt_val)) if gt_val is not None else ""
        skills = ", ".join(r["matched_skills"][:8]) or dim("none")
        breakdown = "0.7×{:.4f}(primary) + 0.3×{:.4f}(keyword)".format(
            r["primary_score"], r["keyword_coverage"]
        )
        print("\n  " + bold(r["id"]) + gt_str)
        print("    Score  : " + "{:.4f}".format(r["final_score"]) + "  =  " + breakdown)
        print("    Skills : " + skills)


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Resume Matching Engine CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--jd",       metavar="FILE", help="Job description file (.txt)")
    parser.add_argument("--resumes",  metavar="DIR",  help="Directory of resume files (.txt or .pdf)")
    parser.add_argument("--labels",   metavar="FILE", help="CSV of ground-truth labels (id,label) for evaluation metrics")
    parser.add_argument("--threshold",metavar="N", type=float, help="Matching mode: only show candidates scoring >= N (0.0–1.0)")
    parser.add_argument("--show-all", action="store_true",     help="Show all candidates even if below threshold")
    parser.add_argument("--top",      metavar="N", type=int,   help="Show only top N results")
    parser.add_argument("--output",   metavar="FILE",          help="Save results to JSON")
    parser.add_argument("--export-html-data", action="store_true", help="Write last_run.json for demo.html")
    parser.add_argument("--no-color", action="store_true",     help="Disable ANSI colours")
    args = parser.parse_args()

    global _USE_COLOR
    if args.no_color or not sys.stdout.isatty():
        _USE_COLOR = False

    # ── Validate threshold ────────────────────────────────────────────────────
    if args.threshold is not None and not (0.0 <= args.threshold <= 1.0):
        sys.exit("[error] --threshold must be between 0.0 and 1.0")

    # ── Determine mode ────────────────────────────────────────────────────────
    using_custom = bool(args.jd or args.resumes)
    mode = "matching" if args.threshold is not None else "evaluation"

    # ── Load data ─────────────────────────────────────────────────────────────
    jd      = _load_jd(args.jd)              if args.jd      else BUILTIN_JD
    resumes = _load_resumes_dir(args.resumes) if args.resumes else BUILTIN_RESUMES

    # Ground truth: explicit --labels > built-in GT > none
    if args.labels:
        ground_truth = _load_labels(args.labels)
    elif not using_custom:
        ground_truth = BUILTIN_GT
    else:
        ground_truth = {}

    # ── Run scorer ────────────────────────────────────────────────────────────
    meta   = scorer_meta()
    scorer = ResumeScorer()
    print_header(meta, jd, mode)
    print("\n  Scoring " + str(len(resumes)) + " resume(s)…", end="", flush=True)

    t0      = time.perf_counter()
    results = scorer.score(jd, resumes)
    elapsed = time.perf_counter() - t0
    print("  done in {:.1f}ms".format(elapsed * 1000))

    if mode == "matching" and args.threshold is not None:
        above = sum(1 for r in results if r["final_score"] >= args.threshold)
        print("  Threshold " + str(args.threshold) + " → " + str(above) + " candidate(s) qualify\n")

    # ── Print ─────────────────────────────────────────────────────────────────
    print_results_table(results, ground_truth, args.threshold, args.show_all, args.top)
    metrics = print_metrics(results, ground_truth)
    print_breakdown(results, ground_truth, args.threshold, args.show_all, args.top)
    print("\n" + "=" * 72 + "\n")

    # ── Persist ───────────────────────────────────────────────────────────────
    payload = {
        "scorer":     meta,
        "blend":      {"primary_weight": SEMANTIC_WEIGHT, "keyword_weight": KEYWORD_WEIGHT},
        "elapsed_ms": round(elapsed * 1000, 2),
        "metrics":    metrics or {},
        "threshold":  args.threshold,
        "results":    results,
    }

    if args.output:
        out = Path(args.output)
        out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print("  Results saved → " + str(out.resolve()) + "\n")

    if args.export_html_data:
        dest = ROOT / "last_run.json"
        dest.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print("  HTML data exported → " + str(dest))
        print("  Serve with:  python -m http.server 8000")
        print("  Then open:   http://localhost:8000/demo.html\n")


if __name__ == "__main__":
    main()
