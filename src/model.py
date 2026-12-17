"""
Скоринг и объяснение финальной модели.

Артефакт (models/final_catboost.joblib) содержит: обученный CatBoost, изотонический калибратор,
порог, список признаков, TF-IDF и словарь навыков. Этот модуль дает к нему простой интерфейс
для демо и LLM-агента.
"""

import joblib
import numpy as np
import pandas as pd
import shap

from .features import FEATURE_COLUMNS

# Человекочитаемые названия признаков для объяснений
FEATURE_LABELS = {
    'req_coverage': 'покрытие обязательного стека', 'req_missing': 'число непокрытых обязательных навыков',
    'nice_coverage': 'покрытие желательных навыков', 'spec_match': 'совпадение специализации',
    'exp_gap': 'запас опыта относительно требуемого (лет)', 'exp_ratio': 'опыт / требуемый опыт',
    'grade_diff': 'грейд кандидата минус грейд вакансии', 'grade_diff_abs': 'расхождение грейдов',
    'english_gap': 'английский относительно требования', 'english_ok': 'английский достаточен',
    'location_ok': 'локация подходит (город / релокация / удаленка)', 'same_city': 'тот же город',
    'format_ok': 'формат работы подходит', 'salary_ratio': 'зарплатное ожидание / верх вилки',
    'tfidf_sim': 'текстовая близость резюме и вакансии', 'title_sim': 'близость должности и названия вакансии',
    'exp_years': 'опыт (лет)', 'grade_num_cand': 'грейд кандидата', 'english_num': 'уровень английского',
    'n_skills': 'число навыков', 'resume_len': 'длина резюме', 'n_jobs': 'число мест работы',
    'last_job_tenure_months': 'срок на последнем месте (мес.)', 'employment_gap_months': 'перерыв в работе (мес.)',
    'jobs_per_year': 'смен работы в год', 'relocation_ready': 'готовность к релокации', 'has_github': 'есть GitHub',
    'certificates_count': 'число сертификатов', 'salary_krub': 'зарплатное ожидание (тыс. руб.)',
    'grade_num_vac': 'грейд вакансии', 'min_experience_years': 'мин. опыт по вакансии', 'is_hot': 'горящая вакансия',
}


def load_artifact(path='models/final_catboost.joblib'):
    return joblib.load(path)


def predict_proba(artifact, features_df):
    """Калиброванная вероятность прохождения скрининга для строк с признаками."""
    raw = artifact['model'].predict_proba(features_df[artifact['feature_columns']])[:, 1]
    return artifact['calibrator'].predict(raw)


def predict_label(artifact, features_df, threshold=None):
    thr = artifact['threshold'] if threshold is None else threshold
    return (predict_proba(artifact, features_df) >= thr).astype(int)


def explain(artifact, features_df, top_n=8):
    """SHAP-вклады признаков для каждой строки. Возвращает список DataFrame (признак, значение, вклад)."""
    X = features_df[artifact['feature_columns']]
    explainer = shap.TreeExplainer(artifact['model'])
    shap_values = explainer.shap_values(X)
    result = []
    for i in range(len(X)):
        table = pd.DataFrame({
            'feature': X.columns,
            'label': [FEATURE_LABELS.get(c, c) for c in X.columns],
            'value': X.iloc[i].values,
            'shap': shap_values[i],
        })
        table = table.reindex(table['shap'].abs().sort_values(ascending=False).index).head(top_n)
        result.append(table.reset_index(drop=True))
    return result
