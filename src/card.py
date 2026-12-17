"""Grounded candidate card, shared by the CLI and the local web demo."""

import math
import re
import unicodedata

SCHEMA_VERSION = "1.0"
STRONG_MATCH = 0.75
BORDERLINE_RATIO = 0.7
CARD_FIELDS = (
    "schema_version", "candidate_id", "vacancy_id", "vacancy_title",
    "score", "threshold", "decision", "strengths", "risks", "missing_skills",
    "salary_note", "recommendation", "generated_by",
)
FACTOR_GROUPS = ("strengths", "risks")
RECOMMENDATIONS = {
    "strong_match": (
        "Приоритетно просмотреть отклик и подтвердить ключевые требования.",
        "Проверить ключевые требования при приоритетном просмотре отклика.",
    ),
    "match": (
        "Рассмотреть отклик и уточнить отмеченные пробелы.",
        "Уточнить отмеченные пробелы при просмотре отклика.",
    ),
    "borderline": (
        "Проверить вручную обязательные требования и недостающие данные.",
        "Вручную уточнить недостающие данные и соответствие обязательным требованиям.",
    ),
    "not_match": (
        "Проверить отмеченные разрывы перед решением по отклику.",
        "Перед решением по отклику уточнить отмеченные разрывы.",
    ),
}
PROTECTED = re.compile(
    r"\b(?:возраст\w*|дата рождения|пол(?: кандидата)?|гендер\w*|"
    r"женщин\w*|мужчин\w*|национальност\w*|гражданств\w*|рас[аыуеой]|"
    r"вероисповедан\w*|религи\w*|инвалидност\w*|беремен\w*|"
    r"семейн\w+ положени\w*|год выпуска|пенсионер\w*|"
    r"age|aged|age group|gender|sex|date of birth|birth_date|graduation_year|"
    r"ethnicity|race|nationality|citizenship|religion|disability|pregnan\w*|"
    r"marital status|\d{1,3}[- ]летн\w*|(?:ему|ей)\s+\d{1,3}\s+(?:лет|год\w*)|"
    r"\d{1,3}[- ]year[- ]old)\b",
    re.IGNORECASE,
)


def has_protected_text(value):
    normalized = unicodedata.normalize("NFKC", value)
    normalized = "".join(char for char in normalized if unicodedata.category(char) != "Cf")
    return bool(PROTECTED.search(" ".join(normalized.split())))


def safe_text(value):
    if not isinstance(value, str) or not value.strip() or has_protected_text(value):
        return "unknown"
    return value.strip()


def decision_for(score, threshold):
    if score >= max(STRONG_MATCH, threshold):
        return "strong_match"
    if score >= threshold:
        return "match"
    if score >= BORDERLINE_RATIO * threshold:
        return "borderline"
    return "not_match"


def finite_number(value):
    if isinstance(value, bool):
        return False
    return isinstance(value, int) or (isinstance(value, float) and math.isfinite(value))


def salary_note(expectation, lower, upper):
    """Amounts are already normalized by the model pipeline to thousands of RUB."""
    known_lower = finite_number(lower) and lower > 0
    known_upper = finite_number(upper) and upper > 0
    if not finite_number(expectation) or expectation <= 0 or not (known_lower or known_upper):
        return "unknown"
    if known_lower and known_upper and lower > upper:
        return "unknown"
    if known_lower and expectation < lower:
        comparison = "ниже нижней границы вилки"
    elif known_upper and expectation > upper:
        comparison = "выше верхней границы вилки"
    elif known_lower and known_upper:
        comparison = "в пределах вилки"
    elif known_lower:
        comparison = "достигают указанной нижней границы"
    else:
        comparison = "укладываются в указанную верхнюю границу"
    displayed = f"{expectation:,.2f}".rstrip("0").rstrip(".").replace(",", " ").replace(".", ",")
    return f"Ожидания {comparison} ({displayed} тыс. ₽ после нормализации)."


def factor_phrases(feature, label, value):
    if value is None:
        return (
            f"Для фактора «{label}» значение отсутствует.",
            f"В исходных данных нет значения для фактора «{label}».",
        )
    displayed = f"{value:.3g}".replace(".", ",")
    technical = f"Значение фактора «{label}» в расчёте модели равно {displayed}."
    percent = f"{value * 100:.3g}".replace(".", ",")
    friendly = {
        "req_coverage": f"В данных подтверждено {percent}% обязательных навыков.",
        "nice_coverage": f"В данных подтверждено {percent}% желательных навыков.",
        "req_missing": f"Обязательных навыков без подтверждения — {displayed}.",
        "spec_match": (
            "Специализации совпали по правилам модели." if value
            else "Специализации различаются по правилам модели."
        ),
        "location_ok": (
            "По правилам модели город, удалённая работа или готовность к переезду подходят."
            if value else "По правилам модели условия по локации расходятся."
        ),
        "salary_ratio": f"Ожидания составляют {percent}% верхней границы зарплатной вилки.",
        "exp_gap": f"Разница между опытом кандидата и минимумом вакансии — {displayed} г.",
        "grade_diff": f"Разница между грейдом кандидата и вакансии — {displayed} ступ.",
        "grade_diff_abs": f"Грейды отличаются на {displayed} ступ.",
        "last_job_tenure_months": f"Срок работы на последнем месте — {displayed} мес.",
        "min_experience_years": f"Минимальный опыт по вакансии — {displayed} г.",
        "jobs_per_year": f"Расчётное число смен работы за год — {displayed}.",
    }.get(feature)
    if friendly:
        return friendly, technical
    return f"{label.capitalize()} — {displayed}.", technical


def make_card(row, score, threshold, contributions):
    decision = decision_for(score, threshold)
    factors = {group: [] for group in FACTOR_GROUPS}
    for item in contributions.itertuples(index=False):
        if not finite_number(item.shap) or item.shap == 0 or has_protected_text(item.label):
            continue
        group = "strengths" if item.shap > 0 else "risks"
        if len(factors[group]) == 3:
            continue
        value = float(item.value) if finite_number(item.value) else None
        factors[group].append({
            "feature": item.feature,
            "label": item.label,
            "value": value,
            "shap": float(item.shap),
            "summary": factor_phrases(item.feature, item.label, value)[0],
        })
    return {
        "schema_version": SCHEMA_VERSION,
        "candidate_id": row.candidate_id,
        "vacancy_id": row.vacancy_id,
        "vacancy_title": safe_text(row.title),
        "score": score,
        "threshold": threshold,
        "decision": decision,
        **factors,
        "missing_skills": sorted(
            skill for skill in row.required_all - row.skills_all if not has_protected_text(skill)
        ),
        "salary_note": salary_note(row.salary_krub, row.salary_from, row.salary_to),
        "recommendation": RECOMMENDATIONS[decision][0],
        "generated_by": "template",
    }


def _factor_errors(factors, group, expected):
    if not isinstance(factors, list):
        return [f"{group}: ожидается список факторов."]
    reference = {item["feature"]: item for item in expected[group]}
    seen = set()
    errors = []
    for item in factors:
        if not isinstance(item, dict) or not isinstance(item.get("feature"), str):
            errors.append(f"{group}: некорректная структура фактора.")
            continue
        feature = item["feature"]
        original = reference.get(feature)
        if original is None or feature in seen or item.keys() != original.keys():
            errors.append(f"{group}: неизвестный или повторяющийся фактор.")
            continue
        seen.add(feature)
        if any(isinstance(item[key], bool) or item[key] != original[key]
               for key in ("label", "value", "shap")):
            errors.append(f"{group}: значение или вклад фактора изменены.")
        if item["summary"] not in factor_phrases(feature, original["label"], original["value"]):
            errors.append(f"{group}: формулировка отсутствует среди подтверждённых вариантов.")
    if seen != reference.keys():
        errors.append(f"{group}: потерян фактор из исходного объяснения.")
    return errors


def _strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)


def validate_card(card, expected):
    """Return all validation errors. The trusted reference is built from model evidence."""
    if not isinstance(card, dict) or card.keys() != set(CARD_FIELDS):
        return ["Поля карточки не соответствуют схеме 1.0."]
    errors = []
    for key in ("score", "threshold"):
        value = card[key]
        if not finite_number(value) or not 0 <= value <= 1:
            errors.append(f"{key}: ожидается число от 0 до 1.")
    if not errors and card["decision"] != decision_for(card["score"], card["threshold"]):
        errors.append("decision: статус не согласован со скором и порогом.")
    for key in ("schema_version", "candidate_id", "vacancy_id", "vacancy_title",
                "score", "threshold", "salary_note", "missing_skills"):
        if card[key] != expected[key]:
            errors.append(f"{key}: значение не подтверждается исходными данными.")
    if card["recommendation"] not in RECOMMENDATIONS[expected["decision"]]:
        errors.append("recommendation: формулировка отсутствует среди подтверждённых вариантов.")
    if card["generated_by"] not in ("template", "llm"):
        errors.append("generated_by: неизвестный источник карточки.")
    for group in FACTOR_GROUPS:
        errors.extend(_factor_errors(card[group], group, expected))
    if any(has_protected_text(text) for text in _strings(card)):
        errors.append("Текст карточки содержит упоминание защищённого признака.")
    return errors
