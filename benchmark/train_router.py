"""Train & ablate multi-head learned routers (LogReg, GBDT, MLP vs Rule) on held-out split."""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from neuroroute.estimator import RuleComplexityEstimator
from neuroroute.features import extract_features
from neuroroute.tools import get_dense_encoder


def load_benchmark(path: str | Path = "data/benchmark.jsonl") -> list[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main() -> None:
    rows = load_benchmark()
    queries = [r["query"] for r in rows]
    tiers = [int(r["expected_tier"]) for r in rows]
    ret_labels = [1 if r["expected_retrieval"] else 0 for r in rows]
    tool_labels = [r["expected_tool"] for r in rows]
    buckets = [r["bucket"] for r in rows]

    idx_all = list(range(len(rows)))
    train_idx, test_idx = train_test_split(
        idx_all, test_size=0.40, random_state=42, stratify=buckets
    )

    train_q = [queries[i] for i in train_idx]
    test_q = [queries[i] for i in test_idx]
    y_train_tier = [tiers[i] for i in train_idx]
    y_test_tier = [tiers[i] for i in test_idx]
    y_train_ret = [ret_labels[i] for i in train_idx]
    y_test_ret = [ret_labels[i] for i in test_idx]
    y_train_tool = [tool_labels[i] for i in train_idx]
    y_test_tool = [tool_labels[i] for i in test_idx]

    tfidf = TfidfVectorizer(ngram_range=(1, 2), max_features=450, stop_words="english")
    x_train_text = tfidf.fit_transform(train_q).toarray()
    x_test_text = tfidf.transform(test_q).toarray()

    scaler = StandardScaler()
    x_train_num = scaler.fit_transform([extract_features(q).to_vector() for q in train_q])
    x_test_num = scaler.transform([extract_features(q).to_vector() for q in test_q])

    enc = get_dense_encoder("sentence-transformers/all-MiniLM-L6-v2")
    use_dense = enc is not None
    dense_dim = 384
    if enc is not None:
        x_train_dense = enc.encode(train_q, normalize_embeddings=True)
        x_test_dense = enc.encode(test_q, normalize_embeddings=True)
        dense_dim = int(x_train_dense.shape[1])
        x_train = np.hstack([x_train_text, x_train_num, x_train_dense])
        x_test = np.hstack([x_test_text, x_test_num, x_test_dense])
    else:
        x_train = np.hstack([x_train_text, x_train_num])
        x_test = np.hstack([x_test_text, x_test_num])

    # Evaluate rule baseline on held-out split
    rule_est = RuleComplexityEstimator()
    rule_preds = [rule_est.estimate(q).tier for q in test_q]
    ablation = [
        {
            "router": "Rule Baseline",
            "tier_accuracy": round(float(accuracy_score(y_test_tier, rule_preds)), 4),
            "tier_macro_f1": round(float(f1_score(y_test_tier, rule_preds, average="macro")), 4),
        }
    ]

    tier_models = {
        "logreg": LogisticRegression(max_iter=1200, C=2.5, random_state=42),
        "gbdt": GradientBoostingClassifier(n_estimators=120, max_depth=3, random_state=42),
        "mlp": MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500, random_state=42),
    }

    for name, clf in tier_models.items():
        clf.fit(x_train, y_train_tier)
        preds = clf.predict(x_test)
        ablation.append(
            {
                "router": name.upper(),
                "tier_accuracy": round(float(accuracy_score(y_test_tier, preds)), 4),
                "tier_macro_f1": round(float(f1_score(y_test_tier, preds, average="macro")), 4),
            }
        )

    # Multi-head auxiliary predictors (retrieval & tool)
    retrieval_clf = LogisticRegression(max_iter=1000, C=2.0, random_state=42)
    retrieval_clf.fit(x_train, y_train_ret)
    ret_acc = float(accuracy_score(y_test_ret, retrieval_clf.predict(x_test)))

    tool_clf = LogisticRegression(max_iter=1000, C=2.0, random_state=42)
    tool_clf.fit(x_train, y_train_tool)
    tool_acc = float(accuracy_score(y_test_tool, tool_clf.predict(x_test)))

    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "learned_router.pkl", "wb") as fp:
        pickle.dump(
            {
                "tfidf": tfidf,
                "scaler": scaler,
                "use_dense": use_dense,
                "dense_model": "sentence-transformers/all-MiniLM-L6-v2",
                "dense_dim": dense_dim,
                "classifier": tier_models["logreg"],
                "tier_models": tier_models,
                "retrieval_clf": retrieval_clf,
                "tool_clf": tool_clf,
            },
            fp,
        )

    split_info = {
        "train_size": len(train_idx),
        "test_size": len(test_idx),
        "test_ids": [rows[i]["id"] for i in test_idx],
        "use_dense_embeddings": use_dense,
        "retrieval_head_accuracy": round(ret_acc, 4),
        "tool_head_accuracy": round(tool_acc, 4),
        "ablation": ablation,
    }
    (out_dir / "split_info.json").write_text(json.dumps(split_info, indent=2), encoding="utf-8")
    (out_dir / "router_ablation.json").write_text(json.dumps(ablation, indent=2), encoding="utf-8")

    print(f"Trained multi-head routers on {len(train_idx)} queries (dense={use_dense}).")
    print(f"Held-out Retrieval head accuracy: {ret_acc:.2%} | Tool head accuracy: {tool_acc:.2%}")
    print("\n=== Held-Out Router Ablation (n =", len(test_idx), ") ===")
    for row in ablation:
        print(f"{row['router']:16s} | Tier Acc: {row['tier_accuracy']*100:5.1f}% | Macro-F1: {row['tier_macro_f1']:.3f}")


if __name__ == "__main__":
    main()
