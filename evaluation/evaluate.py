"""
evaluate.py — Synthetic evaluation dataset + metrics report
Run:  python evaluation/evaluate.py
"""

import sys, os, math
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.matcher import ResumeScorer

# ---------------------------------------------------------------------------
# Synthetic Dataset
# ---------------------------------------------------------------------------

JOB_DESCRIPTION = """
Senior Machine Learning Engineer — Search & Recommendations

We are looking for a Senior ML Engineer to join our Search and Recommendations
team. You will design, train, and deploy large-scale ML models that power
personalized search rankings and content recommendations for 50M+ users.

Responsibilities:
- Design and implement ranking models (LambdaMART, neural ranking, two-tower models)
- Build and maintain ML pipelines using Python, Apache Spark, and Airflow
- Experiment with embedding models (BERT, sentence-transformers) for semantic search
- Collaborate with Data Engineers to manage feature stores (Feast/Tecton)
- Monitor model performance using A/B testing frameworks
- Deploy models to production using Kubernetes and MLflow

Requirements:
- 5+ years of ML engineering experience
- Strong Python skills (NumPy, Pandas, PyTorch, scikit-learn)
- Experience with distributed systems (Spark, Kafka, Flink)
- Familiarity with cloud platforms: AWS (SageMaker, S3, EC2) or GCP (Vertex AI)
- Understanding of information retrieval metrics: NDCG, MAP, MRR
- Experience with A/B testing and statistical significance testing
- Knowledge of SQL and NoSQL databases (PostgreSQL, DynamoDB, Redis)

Preferred:
- Publications in ML conferences (NeurIPS, ICML, KDD, WWW)
- Experience with LLM fine-tuning or RAG pipelines
- Familiarity with Rust or Scala for performance-critical components
"""

RESUMES = {
    "Alice_Chen": """
    Alice Chen — Machine Learning Engineer
    ML Engineer, Spotify (4 years). Built neural collaborative filtering and
    two-tower models for music recommendations. Implemented ranking pipelines using
    LambdaMART and XGBoost in Python/PyTorch. Deployed models on AWS SageMaker and
    EC2; managed feature store with Feast. Ran A/B tests; improved CTR by 18%.
    Worked with Apache Spark, Kafka, and Airflow for data pipelines.
    Data Scientist, Zalando (2 years) — collaborative filtering for fashion recs.
    SKILLS: Python, PyTorch, scikit-learn, Spark, Kafka, Airflow, AWS SageMaker,
    S3, EC2, Feast, PostgreSQL, Redis, Kubernetes, LambdaMART, BERT,
    sentence-transformers, A/B testing, NDCG, MLflow.
    Published at KDD 2022: "Efficient Two-Tower Models for Large-Scale Retrieval"
    """,
    "Bob_Martinez": """
    Bob Martinez — Senior Software Engineer
    Backend Engineer, Shopify (5 years). Built high-throughput REST APIs in Python
    (Django, FastAPI) and Go. Managed PostgreSQL, Redis, DynamoDB. Deployed
    microservices on Kubernetes with CI/CD. Integrated Stripe payment APIs.
    Software Engineer, Startup (2 years) — full-stack React, Node.js, Python.
    SKILLS: Python, Go, JavaScript, Django, FastAPI, React, PostgreSQL, Redis,
    DynamoDB, Kubernetes, Docker, AWS (EC2, S3, RDS), Kafka.
    """,
    "Carol_Singh": """
    Carol Singh — Data Scientist
    Data Scientist, Netflix (3 years). Built recommendation models using matrix
    factorization and collaborative filtering. Experimented with PyTorch models for
    content ranking; analyzed NDCG, MAP metrics. Used scikit-learn, Pandas, NumPy.
    Ran A/B tests; wrote Spark SQL for feature pipelines.
    Junior Data Scientist, Accenture (1 year) — dashboards, basic ML models.
    SKILLS: Python, Pandas, NumPy, scikit-learn, PyTorch, Spark, SQL, A/B testing,
    NDCG, MAP, collaborative filtering, AWS S3.
    """,
    "David_Okafor": """
    David Okafor — NLP Research Engineer
    NLP Engineer, Google (3 years). Fine-tuned BERT, RoBERTa, sentence-transformers
    for semantic search. Built RAG pipelines with LLMs and vector databases
    (Pinecone, Weaviate). Deployed models on GCP Vertex AI.
    Research Intern, DeepMind (6 months). Published at EMNLP 2023.
    SKILLS: Python, PyTorch, HuggingFace Transformers, BERT, sentence-transformers,
    RAG, LLM fine-tuning, GCP Vertex AI, Pinecone, SQL, Docker, Kubernetes.
    """,
    "Eva_Novak": """
    Eva Novak — Data Analyst
    Data Analyst, Retail Corp (4 years). Excel and Power BI dashboards for sales
    reporting. SQL queries from SQL Server databases. Basic Python Pandas scripts.
    Marketing Agency (2 years) — Google Analytics, Facebook Ads reporting.
    SKILLS: SQL, Excel, Power BI, Tableau, Python basic Pandas, Google Analytics.
    """,
    "Frank_Liu": """
    Frank Liu — MLOps Engineer
    MLOps Engineer, Uber (4 years). Built ML platform using Kubernetes, MLflow,
    Airflow. Automated model deployment pipelines and A/B testing infrastructure.
    Worked with data scientists to productionize PyTorch and scikit-learn models.
    Managed AWS: SageMaker, EC2, S3, Kafka, DynamoDB.
    DevOps Engineer, IBM (2 years) — CI/CD, Docker, Kubernetes.
    SKILLS: Python, Kubernetes, Docker, MLflow, Airflow, AWS SageMaker, EC2, S3,
    Kafka, DynamoDB, PostgreSQL, Redis, Spark, CI/CD.
    """,
    "Grace_Kim": """
    Grace Kim — Computer Vision Engineer
    CV Engineer, Tesla (3 years). Trained CNN and transformer models for object
    detection (YOLO, DETR). Used PyTorch, NumPy, OpenCV. Deployed on AWS EC2 GPU.
    Wrote Spark jobs for large-scale image preprocessing.
    Research Assistant, MIT (2 years). Published at CVPR 2022 on self-supervised
    vision transformers.
    SKILLS: Python, PyTorch, OpenCV, NumPy, transformers, Spark, AWS EC2, CUDA,
    scikit-learn, SQL.
    """,
    "Henry_Patel": """
    Henry Patel — Junior Python Developer
    Python Developer, IT Services (1 year). Python scripts for data extraction.
    Basic Django web application development. Bug fixes, unit tests.
    Intern, Local Startup (6 months). Flask REST APIs, basic SQL queries.
    SKILLS: Python, Django, Flask, SQL, HTML, CSS, JavaScript, Git.
    """,
}

# Ground truth: 1.0 = Good Match, 0.5 = Partial, 0.0 = Poor
GROUND_TRUTH = {
    "Alice_Chen":   1.0,
    "Bob_Martinez": 0.0,
    "Carol_Singh":  0.5,
    "David_Okafor": 0.5,
    "Eva_Novak":    0.0,
    "Frank_Liu":    0.5,
    "Grace_Kim":    0.5,
    "Henry_Patel":  0.0,
}

# ---------------------------------------------------------------------------
# Evaluation Metrics
# ---------------------------------------------------------------------------

def ndcg(scores_by_id: dict, gt: dict) -> float:
    """Normalized Discounted Cumulative Gain — measures ranking quality."""
    ranked = sorted(scores_by_id, key=scores_by_id.get, reverse=True)
    ideal  = sorted(gt,           key=gt.get,           reverse=True)
    def dcg(order):
        return sum(gt.get(doc, 0) / math.log2(i + 2) for i, doc in enumerate(order))
    ideal_dcg = dcg(ideal)
    return dcg(ranked) / ideal_dcg if ideal_dcg else 0.0


def precision_at_k(results: list, gt: dict, k: int, threshold: float = 0.75) -> float:
    """Fraction of top-K results that are 'Good Match' (gt == 1.0)."""
    top_k = [r["id"] for r in results[:k]]
    hits  = sum(1 for rid in top_k if gt.get(rid, 0) >= threshold)
    return hits / k


def kendall_tau(results: list, gt: dict) -> float:
    """Concordant-pair ratio between predicted ranking and ground truth."""
    ids = [r["id"] for r in results]
    n   = len(ids)
    concordant = discordant = 0
    for i in range(n):
        for j in range(i + 1, n):
            pred_diff = results[i]["final_score"] - results[j]["final_score"]
            gt_diff   = gt[ids[i]] - gt[ids[j]]
            if pred_diff * gt_diff > 0:
                concordant += 1
            elif pred_diff * gt_diff < 0:
                discordant += 1
    total = concordant + discordant
    return concordant / total if total else 0.0


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run_evaluation():
    scorer  = ResumeScorer()
    results = scorer.score(JOB_DESCRIPTION, RESUMES)

    scores_by_id = {r["id"]: r["final_score"] for r in results}
    ndcg_val = ndcg(scores_by_id, GROUND_TRUTH)
    kt_val   = kendall_tau(results, GROUND_TRUTH)
    p_at_1   = precision_at_k(results, GROUND_TRUTH, k=1)
    p_at_3   = precision_at_k(results, GROUND_TRUTH, k=3)

    label_map = {1.0: "✅ Good", 0.5: "🟡 Partial", 0.0: "❌ Poor"}

    print("=" * 72)
    print("RESUME MATCHING ENGINE — EVALUATION REPORT")
    print("=" * 72)
    print(f"  Scorer: {scorer.mode}")
    print(f"  Job   : Senior ML Engineer — Search & Recommendations\n")
    print(f"{'Rank':<5} {'Candidate':<20} {'Score':>7} {'Primary':>9} {'Keyword':>8} {'GT Label'}")
    print("-" * 72)

    for i, r in enumerate(results, 1):
        gt = GROUND_TRUTH[r["id"]]
        print(f"{i:<5} {r['id']:<20} {r['final_score']:>7.4f} "
              f"{r['primary_score']:>9.4f} {r['keyword_coverage']:>8.4f}  "
              f"{label_map[gt]}")

    print("-" * 72)
    print(f"\n📊 Ranking Metrics:")
    print(f"   nDCG@all     : {ndcg_val:.4f}  (1.0 = perfect)")
    print(f"   Kendall τ    : {kt_val:.4f}  (1.0 = perfect)")
    print(f"   Precision@1  : {p_at_1:.4f}")
    print(f"   Precision@3  : {p_at_3:.4f}")

    print(f"\n📝 Score Breakdown:")
    for r in results:
        gt = GROUND_TRUTH[r["id"]]
        skills_str = ", ".join(r["matched_skills"][:6]) or "none"
        print(f"\n  {r['id']}  [{label_map[gt]}]")
        print(f"    Final: {r['final_score']:.4f} = "
              f"0.7×{r['primary_score']:.4f}(primary) + "
              f"0.3×{r['keyword_coverage']:.4f}(kw)")
        print(f"    Matched skills: {skills_str}")

    print("\n" + "=" * 72)
    return results


if __name__ == "__main__":
    run_evaluation()
