"""Load the supplied model once and score catalogue or submitted pairs."""

import json
from pathlib import Path
from threading import Lock
from uuid import uuid4
from zipfile import ZipFile

import pandas as pd

from .card import make_card, safe_text, validate_card
from .custom_pair import mark_unknown_features, prepare_custom_candidate, prepare_custom_vacancy
from .features import features_for_pairs, prepare_candidates, prepare_vacancies
from .llm import generate_card
from .model import explain, load_artifact, predict_proba

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "final_catboost.joblib"
OUTPUTS = ROOT / "outputs_min"
CANDIDATE_INPUTS = [
    "candidate_id", "resume_updated_at", "grade_self_reported", "english_level", "city",
    "current_position", "desired_salary", "salary_currency", "experience_months",
    "resume_text", "skills", "relocation_ready", "desired_format", "n_jobs",
    "last_job_tenure_months", "employment_gap_months", "github_url", "certificates_count",
]
RESUME_FORM_FIELDS = (
    "position", "resume", "skills", "grade", "english", "city",
    "work_format", "experience_years", "salary_krub",
)
VACANCY_FORM_FIELDS = (
    "title", "description", "required_skills", "grade", "english", "city",
    "work_format", "experience_years", "salary_from", "salary_to",
)
CATALOGUE_VACANCY_FIELDS = (
    *VACANCY_FORM_FIELDS, "nice_to_have_skills", "specialization", "posted_at", "is_hot",
)


def read_dataset(name, **options):
    with ZipFile(ROOT / "dataset.zip") as archive, archive.open(f"dataset/{name}.csv") as stream:
        return pd.read_csv(stream, **options)


def form_snapshot(data, fields):
    return {
        key: value.strip() if isinstance(value, str) else value
        for key in fields if (value := data.get(key)) is not None
    }


class UnknownPair(ValueError):
    pass


class RecruitmentService:
    def __init__(self):
        self.artifact = load_artifact(MODEL_PATH)
        self._model_lock = Lock()
        self.vacancies, _ = prepare_vacancies(read_dataset("vacancies"))
        self.candidates = prepare_candidates(
            read_dataset("candidates", usecols=CANDIDATE_INPUTS), self.artifact["skill_vocab"]
        )
        self.threshold = float(self.artifact["threshold"])
        self.strict_threshold = float(self.artifact["threshold_strict"])
        self.candidate_ids = frozenset(self.candidates.candidate_id)
        self.vacancy_ids = frozenset(self.vacancies.vacancy_id)

    def _catalogue_candidates(self, candidate_id):
        if candidate_id not in self.candidate_ids:
            raise UnknownPair(f"Кандидат {candidate_id!r} не найден. Пример ID: C00023.")
        return self.candidates

    def _catalogue_vacancies(self, vacancy_id):
        if vacancy_id not in self.vacancy_ids:
            raise UnknownPair(f"Вакансия {vacancy_id!r} не найдена. Пример ID: V0001.")
        return self.vacancies

    def vacancy_details(self, vacancy_id):
        vacancies = self._catalogue_vacancies(vacancy_id)
        details = vacancies.loc[vacancies.vacancy_id.eq(vacancy_id)].iloc[0].to_dict()
        details["experience_years"] = details["min_experience_years"]
        details["english"] = details["english_required"]
        return details

    def resume_version(self, candidate):
        if not isinstance(candidate, str):
            return None, form_snapshot(candidate, RESUME_FORM_FIELDS)
        candidates = self._catalogue_candidates(candidate)
        row = candidates.loc[candidates.candidate_id.eq(candidate), CANDIDATE_INPUTS].iloc[0]
        fields = json.loads(row.drop("candidate_id").to_json(date_format="iso", double_precision=15))
        return candidate, fields

    def vacancy_version(self, vacancy):
        if not isinstance(vacancy, str):
            return None, form_snapshot(vacancy, VACANCY_FORM_FIELDS)
        details = self.vacancy_details(vacancy)
        fields = pd.Series({key: details[key] for key in CATALOGUE_VACANCY_FIELDS if key in details})
        return vacancy, json.loads(fields.to_json(date_format="iso", double_precision=15))

    def score(self, candidate_id, vacancy_id, *, strict=False, provider=None):
        candidates = self._catalogue_candidates(candidate_id)
        vacancies = self._catalogue_vacancies(vacancy_id)
        features = features_for_pairs(
            [candidate_id], [vacancy_id], candidates, vacancies, self.artifact["text_sim"]
        )
        return self._card_for_features(features, strict=strict, provider=provider)

    def score_custom(self, candidate, vacancy, *, strict=False):
        """Score a pair specified by catalogue IDs or submitted field dictionaries."""
        custom_candidate = not isinstance(candidate, str)
        custom_vacancy = not isinstance(vacancy, str)
        if not custom_candidate and not custom_vacancy:
            return self.score(candidate, vacancy, strict=strict)

        pair_id = uuid4().hex[:8].upper()
        skill_vocab = set(self.artifact["skill_vocab"])
        if custom_vacancy:
            vacancy_id = f"V-LOCAL-{pair_id}"
            vacancies, required_skills = prepare_custom_vacancy(vacancy, vacancy_id, skill_vocab)
        else:
            vacancy_id = vacancy
            vacancies = self._catalogue_vacancies(vacancy_id)
            required_skills = vacancies.loc[vacancies.vacancy_id.eq(vacancy_id), "required_all"].iloc[0]

        if custom_candidate:
            candidate_id = f"C-LOCAL-{pair_id}"
            candidates = prepare_custom_candidate(candidate, candidate_id, skill_vocab, required_skills)
        else:
            candidate_id = candidate
            candidates = self._catalogue_candidates(candidate_id)
            if required_skills - skill_vocab:
                candidate_row = candidates.loc[candidates.candidate_id.eq(candidate_id), CANDIDATE_INPUTS]
                candidates = prepare_candidates(candidate_row, sorted(skill_vocab | required_skills))

        features = features_for_pairs(
            [candidate_id], [vacancy_id], candidates, vacancies, self.artifact["text_sim"]
        )
        return self._card_for_features(
            mark_unknown_features(features, custom_candidate=custom_candidate), strict=strict, provider=None
        )

    def _card_for_features(self, features, *, strict, provider):
        with self._model_lock:
            score = float(predict_proba(self.artifact, features)[0])
            contributions = explain(self.artifact, features, top_n=len(self.artifact["feature_columns"]))[0]
        threshold = self.strict_threshold if strict else self.threshold
        reference = make_card(features.iloc[0], score, threshold, contributions)
        errors = validate_card(reference, reference)
        if errors:
            raise RuntimeError(" ".join(errors))
        return generate_card(reference, provider) if provider else (reference, None)

    def catalog(self):
        return {
            "candidate_ids": sorted(self.candidate_ids),
            "vacancies": [
                {"id": item.vacancy_id, "title": safe_text(item.title)}
                for item in self.vacancies.sort_values("vacancy_id").itertuples()
            ],
            "thresholds": {"f1": self.threshold, "strict": self.strict_threshold},
        }
