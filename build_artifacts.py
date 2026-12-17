"""Reproduce the product artifacts and audit figures from the supplied model files."""

import json
from pathlib import Path
from shutil import copyfile

import numpy as np
import pandas as pd
from catboost import Pool
from sklearn.metrics import (
    average_precision_score, brier_score_loss, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score,
)

from src.features import build_features
from src.model import load_artifact, predict_proba
from src.service import MODEL_PATH, OUTPUTS, ROOT, RecruitmentService, read_dataset

QUANTILES = (0.95, 0.8, 0.6, 0.4, 0.15)


def write_json(name, content):
    with (OUTPUTS / name).open("w", encoding="utf-8") as file:
        json.dump(content, file, ensure_ascii=False, indent=2, allow_nan=False)
        file.write("\n")


def metrics(labels, scores, threshold):
    predicted = scores >= threshold
    tn, fp, fn, tp = confusion_matrix(labels, predicted).ravel()
    return {
        "threshold": float(threshold),
        "roc_auc": float(roc_auc_score(labels, scores)),
        "pr_auc": float(average_precision_score(labels, scores)),
        "f1": float(f1_score(labels, predicted)),
        "precision": float(precision_score(labels, predicted)),
        "recall": float(recall_score(labels, predicted)),
        "recommended_share": float(predicted.mean()),
        "brier": float(brier_score_loss(labels, scores)),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def examples(scored, service):
    cards = {}

    def card_for(row):
        pair = (row.candidate_id, row.vacancy_id)
        if pair not in cards:
            cards[pair], _ = service.score(*pair)
            if not np.isclose(cards[pair]["score"], row.score, rtol=0, atol=1e-12):
                raise ValueError(f"Скор карточки отличается от пакетного скора для {pair}.")
        return cards[pair]

    quantile_cards = []
    for quantile in QUANTILES:
        target = scored.score.quantile(quantile)
        row = scored.loc[(scored.score - target).abs().idxmin()]
        quantile_cards.append({"quantile": quantile, "card": card_for(row)})

    strong = scored.loc[scored.score.idxmax()]
    near_below = scored.loc[scored.score < service.threshold]
    borderline = near_below.loc[near_below.score.idxmax()]
    weak = scored.loc[(scored.score - 0.05).abs().idxmin()]
    demo = [card_for(row) for row in (strong, borderline, weak)]
    if [card["decision"] for card in demo] != ["strong_match", "borderline", "not_match"]:
        raise ValueError("Демонстрационные пары покрывают меньше трёх уровней решения.")
    return {"demo": demo, "quantiles": quantile_cards}


def group_results(scored, group_column):
    result = []
    for name, part in scored.groupby(group_column, observed=True, dropna=False):
        positives = part[part.passed_screening == 1]
        negatives = part[part.passed_screening == 0]
        result.append({
            "group": str(name) if pd.notna(name) else "нет данных",
            "n": len(part),
            "positive_share": float(part.passed_screening.mean()),
            "recommended_share": float(part.predicted.mean()),
            "tpr": float(positives.predicted.mean()) if len(positives) else None,
            "fpr": float(negatives.predicted.mean()) if len(negatives) else None,
        })
    return result


def audit(applications, cutoff, scored, service):
    train = applications[applications.applied_at < cutoff]
    pairs = ["candidate_id", "vacancy_id"]
    pair_labels = applications.groupby(pairs).passed_screening.agg(["size", "nunique"])
    candidate_info = read_dataset("candidates", usecols=["candidate_id", "gender", "birth_date"])
    scored = scored.merge(candidate_info, on="candidate_id", validate="many_to_one")
    age = (scored.applied_at - pd.to_datetime(
        scored.birth_date, format="mixed", dayfirst=True, errors="coerce"
    )).dt.days / 365.25
    scored["age_group"] = pd.cut(age, [18, 25, 30, 35, 40, 50, 70])
    importance = service.artifact["model"].get_feature_importance(
        Pool(scored[service.artifact["feature_columns"]]), type="ShapValues", thread_count=2
    )
    global_shap = pd.Series(
        np.abs(importance[:, :-1]).mean(axis=0), index=service.artifact["feature_columns"]
    ).sort_values(ascending=False)
    fp = scored[scored.predicted & (scored.passed_screening == 0)]
    fn = scored[~scored.predicted & (scored.passed_screening == 1)]
    unique_pairs = len(pair_labels)
    selected_pairs = scored[pairs].merge(train[pairs].drop_duplicates(), on=pairs)
    return {
        "applications": len(applications),
        "candidates": len(service.candidates),
        "vacancies": len(service.vacancies),
        "unique_pairs": unique_pairs,
        "positive_share": float(applications.passed_screening.mean()),
        "repeated_pairs": int((pair_labels["size"] > 1).sum()),
        "pairs_with_conflicting_labels": int((pair_labels["nunique"] > 1).sum()),
        "train_applications": len(train),
        "test_applications": len(scored),
        "test_rows_with_known_candidate": int(scored.candidate_id.isin(train.candidate_id).sum()),
        "test_rows_with_seen_pair": len(selected_pairs),
        "test_rows_with_later_resume": int((scored.resume_updated_at > scored.applied_at).sum()),
        "global_shap_mean_absolute": global_shap.to_dict(),
        "bias": {group: group_results(scored, group) for group in ("gender", "age_group", "country")},
        "fp_comment_counts": fp.recruiter_comment.fillna("нет данных").value_counts().head(5).to_dict(),
        "fn_low_required_coverage_share": float((fn.req_coverage < 0.4).mean()),
        "effect_scenario": {
            "assumed_annual_unique_pairs": unique_pairs,
            "assumed_minutes_saved_per_covered_pair": 4,
            "assumed_share_of_pairs_with_savings": 0.7,
            "business_hours_saved": unique_pairs * 4 * 0.7 / 60,
            "sensitivity_covered_share": [
                {"covered_share": share, "hours_saved": unique_pairs * 4 * share / 60}
                for share in (0.56, 0.70, 0.84)
            ],
        },
    }


def main():
    service = RecruitmentService()
    applications = read_dataset("applications", parse_dates=["applied_at"])
    cutoff = pd.Timestamp(service.artifact["split_date"])
    test = applications.loc[applications.applied_at >= cutoff]
    scored = build_features(test, service.candidates, service.vacancies,
                            service.artifact["text_sim"]).reset_index(drop=True)
    scored["score"] = predict_proba(service.artifact, scored)
    scored["predicted"] = scored.score >= service.threshold
    baseline = load_artifact(ROOT / "models" / "baseline_logreg.joblib")
    baseline_test = build_features(test, service.candidates, service.vacancies, baseline["text_sim"])
    baseline_scores = baseline["model"].predict_proba(baseline_test[baseline["feature_columns"]])[:, 1]

    results = {
        "split_date": cutoff.date().isoformat(),
        "test_applications": len(scored),
        "models": {
            "baseline_logreg": metrics(scored.passed_screening, baseline_scores, baseline["threshold"]),
            "catboost_f1": metrics(scored.passed_screening, scored.score, service.threshold),
            "catboost_strict": metrics(scored.passed_screening, scored.score, service.strict_threshold),
        },
    }
    sample_cards = examples(scored, service)
    audit_stats = audit(applications, cutoff, scored, service)
    OUTPUTS.mkdir(exist_ok=True)
    write_json("metrics.json", results)
    write_json("sample_cards.json", sample_cards)
    write_json("audit_stats.json", audit_stats)
    copyfile(MODEL_PATH, OUTPUTS / "model.joblib")
    print(f"Артефакты записаны в {Path(OUTPUTS).name}.")


if __name__ == "__main__":
    main()
