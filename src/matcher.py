"""
matcher.py — Resume Matching Engine
====================================
Scoring strategy (auto-selected by what's installed):

  Tier 1 (best)  : sentence-transformers  →  semantic bi-encoder
  Tier 2 (good)  : rank_bm25              →  BM25Okapi lexical scorer
  Tier 3 (basic) : sklearn TF-IDF         →  last-resort fallback

Final score = 0.70 × primary_score  +  0.30 × keyword_coverage

Why BM25 over TF-IDF as the lexical fallback
---------------------------------------------
TF-IDF scores grow *linearly* with term frequency — a resume that mentions
"Python" 20 times scores far higher than one that mentions it 4 times, even
though both clearly know Python. BM25 fixes this with two improvements:

  1. Term saturation (k1=1.5): score approaches an asymptote so repetitions
     have diminishing returns.
  2. Document-length normalisation (b=0.75): a focused 300-word resume is
     not penalised against a verbose 1200-word one.

This is why Elasticsearch, Solr, and Lucene all default to BM25 (since ~2015).
"""

import re
import math
import warnings
from typing import Dict, List

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize

warnings.filterwarnings("ignore", category=FutureWarning)

# ── Optional upgrades ────────────────────────────────────────────────────────

try:
    from sentence_transformers import SentenceTransformer
    _SBERT_AVAILABLE = True
except ImportError:
    _SBERT_AVAILABLE = False

try:
    from rank_bm25 import BM25Okapi
    _BM25_AVAILABLE = True
except ImportError:
    _BM25_AVAILABLE = False

# If neither is installed we fall back to sklearn TF-IDF (always present).
from sklearn.feature_extraction.text import TfidfVectorizer

# ── Blend weights ────────────────────────────────────────────────────────────
SEMANTIC_WEIGHT = 0.70
KEYWORD_WEIGHT  = 0.30

# BM25 hyperparameters (Elasticsearch defaults)
BM25_K1 = 1.5   # term-frequency saturation speed
BM25_B  = 0.75  # document-length normalisation strength

SBERT_MODEL = "all-MiniLM-L6-v2"

# ── Skill token extractor (feeds keyword signal) ─────────────────────────────
_SKILL_RE = re.compile(
    r'\b[A-Z][A-Z0-9+#]{1,10}\b'   # AWS, BERT, C++
    r'|\b[a-zA-Z]+-[a-zA-Z]+\b'    # two-tower, fine-tuning
    r'|\b[A-Za-z]+[\d.]+\b',        # Python3, Node.js
    re.ASCII
)

def _skill_tokens(text: str) -> set:
    return {m.group().lower() for m in _SKILL_RE.finditer(text)}


# ── Tokeniser (shared by BM25 and fallback TF-IDF) ──────────────────────────

def _tokenize(text: str) -> List[str]:
    """Lowercase word-tokenise; sklearn stop-words handled by TfidfVectorizer."""
    return re.sub(r'[^a-z0-9\s]', ' ', text.lower()).split()


# ── Primary scorers ──────────────────────────────────────────────────────────

class _SBERTScorer:
    """Dense semantic scorer via sentence-transformers."""
    def __init__(self):
        self.model = SentenceTransformer(SBERT_MODEL)

    def score(self, jd: str, resumes: List[str]) -> np.ndarray:
        embs = normalize(self.model.encode([jd] + resumes,
                                           convert_to_numpy=True,
                                           show_progress_bar=False))
        return cosine_similarity(embs[:1], embs[1:])[0]


class _BM25Scorer:
    """
    Lexical scorer using rank_bm25 (BM25Okapi).

    BM25 treats the JD as the *query* and each resume as a *document*.
    Scores are not bounded to [0,1], so we min-max normalise them to make
    them compatible with the keyword coverage signal.
    """
    def score(self, jd: str, resumes: List[str]) -> np.ndarray:
        tokenized_corpus = [_tokenize(r) for r in resumes]
        bm25 = BM25Okapi(tokenized_corpus, k1=BM25_K1, b=BM25_B)
        raw = np.array(bm25.get_scores(_tokenize(jd)), dtype=float)
        # Min-max normalise to [0, 1]
        mn, mx = raw.min(), raw.max()
        return (raw - mn) / (mx - mn + 1e-9)


class _TFIDFScorer:
    """
    Last-resort lexical scorer using sklearn TF-IDF + cosine similarity.
    sklearn's TfidfVectorizer uses sublinear_tf which partly mimics BM25's
    saturation, but lacks document-length normalisation.
    """
    def score(self, jd: str, resumes: List[str]) -> np.ndarray:
        vec = TfidfVectorizer(
            analyzer="word",
            ngram_range=(1, 2),
            stop_words="english",
            sublinear_tf=True,
            min_df=1,
            max_features=20_000,
        )
        matrix   = vec.fit_transform([jd] + resumes)
        return cosine_similarity(matrix[:1], matrix[1:])[0]


class _KeywordScorer:
    """
    Exact tech-keyword coverage: always active on top of the primary scorer.
    Prevents semantic models/BM25 from conflating distinct tools (PyTorch ≈ TensorFlow).
    """
    def score(self, jd: str, resumes: List[str]) -> np.ndarray:
        jd_skills = _skill_tokens(jd)
        if not jd_skills:
            return np.zeros(len(resumes))
        return np.array([
            len(jd_skills & _skill_tokens(r)) / len(jd_skills)
            for r in resumes
        ])


# ── Public API ───────────────────────────────────────────────────────────────

class ResumeScorer:
    """
    Resume-to-JD relevance scorer. Auto-selects best available backend:

        sentence-transformers installed  →  semantic bi-encoder  (best)
        rank_bm25 installed              →  BM25Okapi            (good)
        fallback                         →  sklearn TF-IDF       (basic)

    Install upgrades:
        pip install sentence-transformers   # tier 1
        pip install rank-bm25               # tier 2
    """

    def __init__(self):
        if _SBERT_AVAILABLE:
            self._primary = _SBERTScorer()
            self.mode = "sentence-transformers (all-MiniLM-L6-v2)"
        elif _BM25_AVAILABLE:
            self._primary = _BM25Scorer()
            self.mode = "BM25Okapi (rank_bm25)"
        else:
            self._primary = _TFIDFScorer()
            self.mode = "sklearn TF-IDF (fallback)"
        self._keyword = _KeywordScorer()

    def score(self, job_description: str, resumes: Dict[str, str]) -> List[Dict]:
        """
        Parameters
        ----------
        job_description : str
        resumes         : {candidate_id: resume_text}

        Returns
        -------
        List[dict] sorted by final_score descending.
        Keys: id, final_score, primary_score, keyword_coverage,
              matched_skills, scorer_mode
        """
        ids, texts = list(resumes.keys()), list(resumes.values())

        primary  = self._primary.score(job_description, texts)
        keyword  = self._keyword.score(job_description, texts)
        final    = np.clip(SEMANTIC_WEIGHT * primary + KEYWORD_WEIGHT * keyword, 0, 1)

        jd_skills = _skill_tokens(job_description)
        results = [
            {
                "id":               ids[i],
                "final_score":      round(float(final[i]),   4),
                "primary_score":    round(float(primary[i]), 4),
                "keyword_coverage": round(float(keyword[i]), 4),
                "matched_skills":   sorted(jd_skills & _skill_tokens(texts[i])),
                "scorer_mode":      self.mode,
            }
            for i in range(len(ids))
        ]
        results.sort(key=lambda x: x["final_score"], reverse=True)
        return results
