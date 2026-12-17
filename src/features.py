"""
Нормализация данных и построение признаков для Recruitment AI.

Модуль используется и в ноутбуках, и в демо / LLM-агенте, чтобы преобразования
везде были одинаковыми. Логика и словари взяты из notebooks/02_feature_analysis.ipynb.

Основные функции:
    prepare_vacancies(vacancies)            -> вакансии с нормализованными полями
    prepare_candidates(candidates, vocab)   -> кандидаты с нормализованными полями
    TextSimilarity().fit(...)               -> TF-IDF-близость резюме и описания
    build_features(applications, candidates, vacancies, text_sim) -> таблица откликов с признаками
"""

import re
import difflib
import hashlib

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer


# ---------------------------------------------------------------------------
# Словари
# ---------------------------------------------------------------------------

GRADE_ORDER = {'Junior': 0, 'Middle': 1, 'Senior': 2, 'Lead': 3}

# 0 — нет, 1 — A1, 2 — A2, 3 — B1, 4 — B2, 5 — C1, 6 — C2
ENGLISH_MAP = {
    'нет': 0, 'не владею': 0,
    'a1': 1, 'начальный': 1, 'базовый': 1, 'basic': 1, 'elementary': 1,
    'a2': 2, 'pre-intermediate': 2, 'читаю документацию': 2,
    'b1': 3, 'intermediate': 3, 'средний': 3, 'разговорный': 3, 'технический': 3,
    'b2': 4, 'b2+': 4, 'upper-intermediate': 4, 'upper intermediate': 4,
    'c1': 5, 'advanced': 5, 'свободный': 5, 'fluent': 5,
    'c2': 6,
}
ENGLISH_REQUIRED_MAP = {'нет': 0, 'a2': 2, 'b1': 3, 'b2': 4}

CITY_MAP = {
    'москва': 'Москва', 'г. москва': 'Москва', 'москва и мо': 'Москва', 'мск': 'Москва', 'moscow': 'Москва',
    'санкт-петербург': 'Санкт-Петербург', 'спб': 'Санкт-Петербург', 'saint petersburg': 'Санкт-Петербург',
    'питер': 'Санкт-Петербург', 'с.-петербург': 'Санкт-Петербург',
    'минск': 'Минск', 'г. минск': 'Минск', 'minsk': 'Минск',
    'ростов-на-дону': 'Ростов-на-Дону', 'ростов': 'Ростов-на-Дону',
    'нижний новгород': 'Нижний Новгород', 'н. новгород': 'Нижний Новгород', 'нн': 'Нижний Новгород',
}
BELARUS_CITIES = {'Минск', 'Гомель'}

# Синонимы, транслит и частые сокращения навыков → канонический термин из словаря вакансий
SKILL_SYNONYMS = {
    'докер': 'docker', 'doker': 'docker', 'docker-compose': 'docker',
    'джава': 'java', 'java se': 'java', 'java 17': 'java', 'jaa 17': 'java',
    'питон': 'python', 'python3': 'python', 'python 3': 'python', 'pyhton': 'python', 'phton': 'python',
    'питн': 'python', 'пион': 'python',
    'js': 'javascript', 'java script': 'javascript', 'ts': 'typescript',
    'реакт': 'react', 'react.js': 'react', 'reactjs': 'react', 'ракт': 'react',
    'котлин': 'kotlin', 'колин': 'kotlin', 'котлн': 'kotlin',
    'линукс': 'linux', 'unix': 'linux', 'unix/linux': 'linux', 'линкс': 'linux', 'линус': 'linux',
    'постгрес': 'postgresql', 'postgres': 'postgresql', 'pg': 'postgresql', 'sql (postgresql)': 'postgresql',
    'потгрес': 'postgresql', 'пострес': 'postgresql', 'postgressql': 'postgresql',
    'k8s': 'kubernetes', 'кубер': 'kubernetes',
    'apache kafka': 'kafka', 'apachekafka': 'kafka',
    'rest': 'rest api', 'restful': 'rest api', 'restapi': 'rest api',
    'ci': 'ci/cd', 'cd': 'ci/cd', 'cicd': 'ci/cd', 'ci cd': 'ci/cd',
    'spring': 'spring framework', 'springboot': 'spring boot', 'spring-boot': 'spring boot',
    'ручное тестирование': 'manual testing', 'manual qa': 'manual testing',
    'техники тест-дизайна': 'test design', 'тест-дизайн': 'test design',
    'тестирование api': 'api testing', 'api-тестирование': 'api testing',
    'a': 'a/b testing', 'b testing': 'a/b testing', 'a/b': 'a/b testing', 'a/b тесты': 'a/b testing',
    'ab-тесты': 'a/b testing', 'b тесты': 'a/b testing', 'ab тесты': 'a/b testing',
    'golang': 'go', 'dotnet': '.net', 'net core': 'asp.net core', 'c sharp': 'c#', 'си шарп': 'c#', 'сишарп': 'c#',
    'msa': 'microservices', 'микросервисы': 'microservices',
    'панды': 'pandas', 'sklearn': 'scikit-learn', 'scikit learn': 'scikit-learn',
    'ml': 'machine learning', 'машинное обучение': 'machine learning',
    'мат. статистика': 'statistics', 'статистика': 'statistics',
    'user stories': 'user story', 'us': 'user story',
    'выявление требований': 'requirements gathering', 'сбор требований': 'requirements gathering',
    'sql server': 'ms sql', 'mssql': 'ms sql', 't-sql': 'ms sql',
    'gitlab': 'gitlab ci', 'github': 'git',
}

# Специализация по названию должности / вакансии. Порядок важен: первое совпадение побеждает.
SPEC_RULES = [
    ('android', ['android']),
    ('ios', ['ios']),
    ('golang', ['golang', 'go-', '(go)']),
    ('dotnet', ['.net', 'c#']),
    ('data_science', ['data', ' ds', 'ml', 'machine learning']),
    ('qa', ['qa', 'тест']),
    ('devops', ['devops', 'sre', 'системный инженер']),
    ('analyst', ['аналитик', 'analyst']),
    ('frontend', ['react', 'frontend', 'веб', 'web', 'vue', 'angular']),
    ('python_backend', ['python']),
    ('java', ['java']),
]

# Допущение: средний курс за период. Уточнить у заказчика.
RATE_TO_RUB = {'RUB': 1.0, 'USD': 80.0, 'BYN': 27.0}
SALARY_CAP_KRUB = 1000          # ожидания выше 1 млн руб. считаем ошибкой ввода
EXPERIENCE_CAP_MONTHS = 360     # опыт больше 30 лет обрезаем

SKILL_SPLIT_PATTERN = r'\s*[,;|]\s*|\s+/\s+'   # разделители в поле skills кандидата


# ---------------------------------------------------------------------------
# Нормализация отдельных полей
# ---------------------------------------------------------------------------

def normalize_grade(value):
    """'Мидл', 'middle+', 'Старший' ... -> Junior / Middle / Senior / Lead."""
    if not isinstance(value, str):
        return np.nan
    v = value.lower()
    if any(w in v for w in ['lead', 'лид', 'руковод', 'ведущ']):
        return 'Lead'
    if any(w in v for w in ['senior', 'сеньор', 'старш']):
        return 'Senior'
    if any(w in v for w in ['middle', 'мидл']):
        return 'Middle'
    if any(w in v for w in ['junior', 'джун', 'младш', 'стаж']):
        return 'Junior'
    return np.nan


def normalize_english(value):
    """Уровень английского в свободной форме -> число 0..6."""
    if not isinstance(value, str):
        return np.nan
    return ENGLISH_MAP.get(value.lower().strip(), np.nan)


def normalize_city(value):
    if not isinstance(value, str):
        return np.nan
    return CITY_MAP.get(value.lower().strip(), value.strip())


def specialization_from_title(title):
    if not isinstance(title, str):
        return np.nan
    t = title.lower()
    for spec, keywords in SPEC_RULES:
        if any(k in t for k in keywords):
            return spec
    return np.nan


def salary_to_krub(amount, currency):
    """Зарплатное ожидание -> тысячи рублей. Учитывает валюту и ввод 'в тысячах'."""
    if pd.isna(amount) or pd.isna(currency) or currency not in RATE_TO_RUB:
        return np.nan
    rub = amount * RATE_TO_RUB[currency]
    if currency == 'RUB' and amount < 1000:
        rub = amount * 1000
    if currency in ('USD', 'BYN') and amount < 100:
        rub = rub * 1000
    return min(rub / 1000, SALARY_CAP_KRUB)


def experience_from_text(text):
    """Общий стаж в месяцах из шаблонной строки резюме."""
    if not isinstance(text, str):
        return np.nan
    m = re.search(r'Опыт работы: (\d+) лет (\d+) мес', text)
    if m:
        return int(m.group(1)) * 12 + int(m.group(2))
    m = re.search(r'Общий стаж (\d+) мес', text)
    return int(m.group(1)) if m else np.nan


# ---------------------------------------------------------------------------
# Навыки
# ---------------------------------------------------------------------------

def build_skill_vocab(vacancies):
    """Эталонный словарь навыков: все required / nice_to_have из вакансий (в нижнем регистре)."""
    raw = pd.concat([vacancies.required_skills.dropna(), vacancies.nice_to_have_skills.dropna()])
    return sorted(set(raw.str.split(', ').explode().str.strip().str.lower()))


def normalize_skill(token, vocab):
    """Одно написание навыка -> канонический термин из vocab (или None)."""
    t = token.strip().lower()
    if not t:
        return None
    if t in vocab:
        return t
    if t in SKILL_SYNONYMS:
        return SKILL_SYNONYMS[t]
    close = difflib.get_close_matches(t, vocab, n=1, cutoff=0.8)
    return close[0] if close else None


def parse_skill_list(text, vocab, pattern=SKILL_SPLIT_PATTERN):
    """Строка с навыками -> множество канонических терминов."""
    if not isinstance(text, str):
        return set()
    return {s for s in (normalize_skill(t, vocab) for t in re.split(pattern, text)) if s}


def _text_patterns(vocab):
    patterns = {term: term for term in vocab}
    patterns.update({syn: canon for syn, canon in SKILL_SYNONYMS.items() if len(syn) > 2})
    return {p: (re.compile(r'(?<![a-zа-я0-9])' + re.escape(p) + r'(?![a-zа-я0-9])'), canon)
            for p, canon in patterns.items()}


def skills_from_text(text, compiled_patterns):
    """Навыки, упомянутые в тексте резюме."""
    if not isinstance(text, str):
        return set()
    t = text.lower()
    return {canon for regex, canon in compiled_patterns.values() if regex.search(t)}


def requirements_from_description(text, vocab):
    """Требуемые навыки из шаблонного описания вакансии ('- опыт работы с X')."""
    if not isinstance(text, str):
        return set()
    lines = re.findall(r'- опыт работы с (.+)', text)
    return {s for s in (normalize_skill(l, vocab) for l in lines) if s}


def coverage(cand_set, req_set):
    """Доля требуемых навыков, которые есть у кандидата."""
    return len(cand_set & req_set) / len(req_set) if req_set else np.nan


# ---------------------------------------------------------------------------
# Подготовка таблиц
# ---------------------------------------------------------------------------

def prepare_vacancies(vacancies):
    v = vacancies.copy()
    vocab = build_skill_vocab(v)
    v['posted_at'] = pd.to_datetime(v.posted_at)
    v['grade_num'] = v.grade.map(GRADE_ORDER)
    v['english_req_num'] = v.english_required.str.lower().map(ENGLISH_REQUIRED_MAP)
    v['spec'] = v.specialization.fillna(v.title.map(specialization_from_title))
    v['required_set'] = v.required_skills.map(lambda s: parse_skill_list(s, vocab, r',\s*'))
    v['nice_set'] = v.nice_to_have_skills.map(lambda s: parse_skill_list(s, vocab, r',\s*'))
    from_desc = v.description.map(lambda d: requirements_from_description(d, vocab))
    v['required_all'] = [r if r else d for r, d in zip(v.required_set, from_desc)]
    return v, vocab


def prepare_candidates(candidates, vocab):
    c = candidates.copy()
    compiled = _text_patterns(vocab)
    c['resume_updated_at'] = pd.to_datetime(c.resume_updated_at)
    c['grade_norm'] = c.grade_self_reported.map(normalize_grade)
    c['grade_num'] = c.grade_norm.map(GRADE_ORDER)
    c['english_num'] = c.english_level.map(normalize_english)
    c['city_norm'] = c.city.map(normalize_city)
    c['country'] = np.where(c.city_norm.isin(BELARUS_CITIES), 'BY', 'RU')
    c['spec'] = c.current_position.map(specialization_from_title)
    c['salary_krub'] = [salary_to_krub(a, cur) for a, cur in zip(c.desired_salary, c.salary_currency)]
    exp = c.experience_months.fillna(c.resume_text.map(experience_from_text))
    c['exp_years'] = exp.clip(upper=EXPERIENCE_CAP_MONTHS) / 12
    c['skills_set'] = c.skills.map(lambda s: parse_skill_list(s, vocab))
    c['skills_from_text'] = c.resume_text.map(lambda t: skills_from_text(t, compiled))
    c['skills_all'] = [a | b for a, b in zip(c.skills_set, c.skills_from_text)]
    c['resume_len'] = c.resume_text.str.len()
    # Группа для валидации: клоны (одинаковый текст резюме) должны попадать в один фолд
    c['group_id'] = c.resume_text.fillna(c.candidate_id).map(lambda t: hashlib.md5(t.encode()).hexdigest()[:12])
    return c


# ---------------------------------------------------------------------------
# Текстовая близость
# ---------------------------------------------------------------------------

class TextSimilarity:
    """TF-IDF-близость резюме и описания вакансии, а также должности и названия вакансии.

    fit() обучается на текстах (без меток), поэтому его можно вызывать на train-части.
    """

    def fit(self, resume_texts, vacancy_descriptions, positions, titles):
        self.text_vec = TfidfVectorizer(lowercase=True, min_df=3, ngram_range=(1, 2), max_features=20000)
        self.text_vec.fit(pd.concat([pd.Series(resume_texts).fillna(''), pd.Series(vacancy_descriptions).fillna('')]))
        self.title_vec = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 4))
        self.title_vec.fit(pd.concat([pd.Series(positions).fillna(''), pd.Series(titles).fillna('')]))
        return self

    @staticmethod
    def _rowwise_cosine(a, b):
        return np.asarray(a.multiply(b).sum(axis=1)).ravel()

    def transform(self, resume_texts, vacancy_descriptions, positions, titles):
        """Для попарно выровненных списков (i-е резюме против i-го описания) возвращает две близости."""
        text_sim = self._rowwise_cosine(self.text_vec.transform(pd.Series(resume_texts).fillna('')),
                                        self.text_vec.transform(pd.Series(vacancy_descriptions).fillna('')))
        title_sim = self._rowwise_cosine(self.title_vec.transform(pd.Series(positions).fillna('')),
                                         self.title_vec.transform(pd.Series(titles).fillna('')))
        return text_sim, title_sim


# ---------------------------------------------------------------------------
# Признаки отклика
# ---------------------------------------------------------------------------

# Признаки, которые идут в модель. Защищенные (пол, возраст) и утечки сюда не входят.
FEATURE_COLUMNS = [
    # соответствие кандидат × вакансия
    'req_coverage', 'req_missing', 'nice_coverage', 'spec_match',
    'exp_gap', 'exp_ratio', 'grade_diff', 'grade_diff_abs',
    'english_gap', 'english_ok', 'location_ok', 'same_city', 'format_ok',
    'salary_ratio', 'tfidf_sim', 'title_sim',
    # кандидат
    'exp_years', 'grade_num_cand', 'english_num', 'n_skills', 'resume_len',
    'n_jobs', 'last_job_tenure_months', 'employment_gap_months', 'jobs_per_year',
    'relocation_ready', 'has_github', 'certificates_count', 'salary_krub',
    # вакансия
    'grade_num_vac', 'min_experience_years', 'is_hot',
]


def build_features(applications, candidates_prepared, vacancies_prepared, text_sim=None):
    """Собирает таблицу откликов с признаками. Возвращает DataFrame: исходные столбцы + FEATURE_COLUMNS."""
    df = (applications.copy()
          .merge(candidates_prepared, on='candidate_id', how='left')
          .merge(vacancies_prepared, on='vacancy_id', how='left', suffixes=('_cand', '_vac')))
    df['applied_at'] = pd.to_datetime(df.applied_at)

    # стек
    df['req_coverage'] = [coverage(c, r) for c, r in zip(df.skills_all, df.required_all)]
    df['req_missing'] = [len(r - c) if r else np.nan for c, r in zip(df.skills_all, df.required_all)]
    df['nice_coverage'] = [coverage(c, n) for c, n in zip(df.skills_all, df.nice_set)]
    df['n_skills'] = df.skills_all.map(len)
    df['spec_match'] = (df.spec_cand == df.spec_vac).astype(int)

    # опыт и грейд
    df['exp_gap'] = df.exp_years - df.min_experience_years
    df['exp_ratio'] = df.exp_years / (df.min_experience_years + 1)
    df['grade_diff'] = df.grade_num_cand - df.grade_num_vac
    df['grade_diff_abs'] = df.grade_diff.abs()

    # английский
    df['english_gap'] = df.english_num - df.english_req_num
    df['english_ok'] = (df.english_num >= df.english_req_num).astype(float).where(df.english_num.notna())

    # локация и формат
    df['same_city'] = (df.city_norm == df.city_vac).astype(int)
    df['location_ok'] = ((df.work_format == 'Удаленно') | (df.same_city == 1) | (df.relocation_ready == 1)).astype(int)
    df['format_ok'] = ((df.desired_format == df.work_format) | (df.desired_format == 'Любой')) \
        .astype(float).where(df.desired_format.notna())

    # зарплата
    df['salary_ratio'] = df.salary_krub / df.salary_to

    # прочее
    df['has_github'] = df.github_url.notna().astype(int)
    df['jobs_per_year'] = df.n_jobs / df.exp_years.clip(lower=0.5)

    # текст
    if text_sim is not None:
        df['tfidf_sim'], df['title_sim'] = text_sim.transform(df.resume_text, df.description,
                                                              df.current_position, df.title)
    else:
        df['tfidf_sim'] = np.nan
        df['title_sim'] = np.nan
    return df


def features_for_pairs(candidate_ids, vacancy_ids, candidates_prepared, vacancies_prepared, text_sim=None):
    """Признаки для произвольных пар кандидат–вакансия (для демо и агента): без таблицы откликов."""
    pairs = pd.DataFrame({
        'application_id': [f'demo_{i}' for i in range(len(candidate_ids))],
        'candidate_id': list(candidate_ids),
        'vacancy_id': list(vacancy_ids),
        'applied_at': pd.Timestamp.today().normalize(),
    })
    return build_features(pairs, candidates_prepared, vacancies_prepared, text_sim)
