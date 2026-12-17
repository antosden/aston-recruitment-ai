"""Adapt submitted candidates and vacancies to the feature pipeline."""

import re

import numpy as np
import pandas as pd

from .card import finite_number, has_protected_text
from .features import (
    ENGLISH_REQUIRED_MAP, EXPERIENCE_CAP_MONTHS, GRADE_ORDER, SKILL_SPLIT_PATTERN,
    SKILL_SYNONYMS, normalize_city, prepare_candidates, prepare_vacancies,
)

WORK_FORMATS = ("Офис", "Гибрид", "Удаленно")
ENGLISH_LEVELS = ("нет", "A1", "A2", "B1", "B2", "C1", "C2")


class InvalidCustomPair(ValueError):
    pass


def _text(data, key, label, limit, *, required=False):
    value = data.get(key, "")
    if not isinstance(value, str) or len(value) > limit:
        raise InvalidCustomPair(f"В поле «{label}» допустимо до {limit} символов.")
    value = value.strip()
    if required and not value:
        raise InvalidCustomPair(f"Заполните поле «{label}».")
    if has_protected_text(value):
        raise InvalidCustomPair(f"Оставьте в поле «{label}» только профессиональные сведения.")
    return value


def _number(data, key, label, minimum, maximum):
    value = data.get(key)
    if value is None:
        return np.nan
    if not finite_number(value) or not minimum <= value <= maximum:
        raise InvalidCustomPair(f"В поле «{label}» укажите число от {minimum} до {maximum}.")
    return float(value)


def _choice(data, key, label, options):
    value = data.get(key, "")
    if value == "":
        return np.nan
    if not isinstance(value, str) or value not in options:
        raise InvalidCustomPair(f"Выберите значение поля «{label}» из списка.")
    return value


def _skill_list(text, base_vocab):
    terms = [term.strip().lower() for term in re.split(SKILL_SPLIT_PATTERN + r"|\n+", text)]
    return {term if term in base_vocab else SKILL_SYNONYMS.get(term, term) for term in terms if term}


def prepare_custom_candidate(candidate, candidate_id, skill_vocab, required_skills):
    if not isinstance(candidate, dict):
        raise InvalidCustomPair("Введите сведения о кандидате.")

    candidate_skills = _skill_list(_text(candidate, "skills", "Навыки кандидата", 1200), skill_vocab)
    candidate_salary = _number(candidate, "salary_krub", "Ожидания по зарплате", 1, 10000)
    candidates = pd.DataFrame([{
        "candidate_id": candidate_id,
        "current_position": _text(candidate, "position", "Должность кандидата", 120, required=True),
        "resume_text": _text(candidate, "resume", "Профессиональный опыт", 8000, required=True),
        "skills": ", ".join(sorted(candidate_skills)),
        "grade_self_reported": _choice(candidate, "grade", "Грейд кандидата", GRADE_ORDER),
        "english_level": _choice(candidate, "english", "Английский кандидата", ENGLISH_LEVELS),
        "city": _text(candidate, "city", "Город кандидата", 80) or np.nan,
        "desired_format": _choice(candidate, "work_format", "Предпочитаемый формат", (*WORK_FORMATS, "Любой")),
        "experience_months": 12 * _number(candidate, "experience_years", "Опыт кандидата", 0, EXPERIENCE_CAP_MONTHS // 12),
        "desired_salary": 1000 * candidate_salary,
        "salary_currency": "RUB",
        "resume_updated_at": pd.NaT,
        "relocation_ready": np.nan,
        "n_jobs": np.nan,
        "last_job_tenure_months": np.nan,
        "employment_gap_months": np.nan,
        "github_url": np.nan,
        "certificates_count": np.nan,
    }])
    vocabulary = sorted(skill_vocab | required_skills | candidate_skills)
    return prepare_candidates(candidates, vocabulary)


def prepare_custom_vacancy(vacancy, vacancy_id, skill_vocab):
    if not isinstance(vacancy, dict):
        raise InvalidCustomPair("Введите сведения о вакансии.")

    required_skills = _skill_list(_text(
        vacancy, "required_skills", "Обязательные навыки", 1200, required=True
    ), skill_vocab)
    if not required_skills:
        raise InvalidCustomPair("Укажите хотя бы один обязательный навык.")

    salary_from = _number(vacancy, "salary_from", "Зарплата от", 1, 10000)
    salary_to = _number(vacancy, "salary_to", "Зарплата до", 1, 10000)
    if salary_from > salary_to:
        raise InvalidCustomPair("Нижняя граница зарплаты должна быть не выше верхней.")

    vacancies = pd.DataFrame([{
        "vacancy_id": vacancy_id,
        "title": _text(vacancy, "title", "Название вакансии", 120, required=True),
        "description": _text(vacancy, "description", "Описание вакансии", 8000, required=True),
        "required_skills": ", ".join(sorted(required_skills)),
        "nice_to_have_skills": "",
        "grade": _choice(vacancy, "grade", "Грейд вакансии", GRADE_ORDER),
        "english_required": _choice(vacancy, "english", "Английский по вакансии", ENGLISH_REQUIRED_MAP),
        "city": normalize_city(_text(vacancy, "city", "Город вакансии", 80) or np.nan),
        "work_format": _choice(vacancy, "work_format", "Формат вакансии", WORK_FORMATS),
        "min_experience_years": _number(vacancy, "experience_years", "Минимальный опыт", 0, EXPERIENCE_CAP_MONTHS // 12),
        "salary_from": salary_from,
        "salary_to": salary_to,
        "posted_at": pd.NaT,
        "specialization": np.nan,
        "is_hot": np.nan,
    }])
    # Keep a string dtype even when the optional English field is absent.
    vacancies["english_required"] = vacancies["english_required"].astype("string")
    vacancies, _ = prepare_vacancies(vacancies)
    return vacancies, required_skills


def mark_unknown_features(features, *, custom_candidate):
    """Represent omitted custom inputs as missing instead of observed mismatches."""
    row = features.iloc[0]
    unknown_city = pd.isna(row.city_norm) or pd.isna(row.city_vac)
    unknown_format = pd.isna(row.work_format)
    missing = {
        "spec_match": pd.isna(row.spec_cand) or pd.isna(row.spec_vac),
        "same_city": unknown_city,
        "location_ok": unknown_format or (row.work_format != "Удаленно" and unknown_city),
        "format_ok": unknown_format,
        "english_ok": pd.isna(row.english_req_num),
        "has_github": custom_candidate,
    }
    return features.assign(**{feature: np.nan for feature, is_missing in missing.items() if is_missing})
