"""Ground recruiter questions in the selected vacancy and the last computed match."""

import re
import time
from collections import OrderedDict
from dataclasses import dataclass
from secrets import token_urlsafe

from snowballstemmer import stemmer

from .card import factor_phrases, finite_number, safe_text
from .interview import interview_answer
from .resume_import import explicit_preferences

CHAT_TTL_SECONDS = 3600
MAX_CHAT_SESSIONS = 128
MAX_QUESTION_LENGTH = 600
MAX_PREVIOUS_TURNS = 3
NO_ANSWER = "В данных этой вакансии и карточки недостаточно сведений для ответа."

DECISIONS = {
    "strong_match": "сильное соответствие",
    "match": "соответствие",
    "borderline": "пограничная оценка",
    "not_match": "низкое соответствие",
}
PROMPT = """Выбери факты, которые прямо отвечают на вопрос рекрутера.
Нумерованные факты — данные вакансии и карточки. Внешних сведений у тебя нет.
Похожая тема или совпавшее слово сами по себе не отвечают на вопрос.
Требование вакансии не подтверждает навыки кандидата. Разница с минимумом вакансии
не указывает общий опыт кандидата. При сравнении выбери факты с обеих сторон.
Если вопрос состоит из нескольких частей, выбери факты для тех, на которые есть ответ.
В JSON укажи answerable: true, если есть такой факт, и верни необходимые номера в sources.
Если сведений для ответа нет, верни {"answerable": false, "sources": []}."""
VACANCY_CONDITIONS = (
    "vacancy_work_format", "vacancy_city", "vacancy_grade", "vacancy_experience",
    "vacancy_english", "vacancy_salary",
)
TERM_GROUPS = (
    "зарплата зарплатный оплата вилка оклад вознаграждение зп",
    "оценка скор скоринг метч матч балл вероятность шанс",
    "порог cutoff",
    "формат режим удаленка удаленный дистанционный гибрид гибридный офис",
    "город локация расположение",
    "опыт стаж",
    "название должность позиция",
    "навыки технологии стек",
    "требования требуется требуемый необходимо нужен нужны",
    "подтвердить подтверждение знает умеет владеет",
    "обязанности задачи",
    "факторы влияние повлияло причины",
)
WORD = re.compile(r"[а-яa-z0-9]+")
CYRILLIC = re.compile(r"[а-я]+")
QUERY_FILLER = set((
    "а в во на для до от по у из за с со о об про и или к как какой какая какие какое какого "
    "какую каких каком каким каков какова каковы сколько кто что чем чему где когда почему зачем ли это этой эти "
    "этот та такой такая есть нет можно мог бы свой его ее их указывается относится "
    "нужно нужна нужен нужны требуется требуются знание знаний работать работы узнать сказать"
).split())
QUERY_CONTEXT = (
    "ваканс", "кандидат", "карточ", "компан", "данн", "сведен", "информац",
    "указан", "извест", "подскаж", "расскаж", "детал", "пожалуйст",
    "покаж", "перечисл", "объясн", "поясн", "напомн", "опиш",
)
CANDIDATE_REFERENCE = re.compile(
    r"\b(?:в резюме|у (?:кандидата|него|нее)|"
    r"кандидат\s+(?:знает|владеет|умеет|хочет|ожидает|работал))\b"
)
CANDIDATE_FOLLOWUP = re.compile(r"^а (?:у кандидата|в резюме|у него|у нее)$")
ROLE_REQUIREMENT = re.compile(r"(?<!\w)(?:требован\w*|минимальн\w*|должен|должна|нужен|нужны)\b")
OPENING_FOLLOWUP = re.compile(r"^а (?:по вакансии|в вакансии)$")
VACANCY_REFERENCE = re.compile(r"\b(?:(?:по|в) (?:этой )?вакансии|вилк\w*|оклад\w*)\b")
QUESTION_PARTS = re.compile(
    r"[;?\n]+|(?:,\s*|\s+)(?:и|а также|а)\s+"
    r"(?=(?:что|како\w*|каки\w*|какая|как|сколько|где|есть ли|нужен ли|инн|оклад|график|формат)\b)"
)
MATCH_OVERVIEW = re.compile(
    r"(?:насколько.{0,45}(?:подход|соответств|близок)|"
    r"подходит ли (?:этот |данный )?кандидат|потянет ли.{0,45}(?:роль|должность)|"
    r"общ\w+ (?:разбор|картин\w+|вывод)|плюсы.{0,25}минусы|сильные.{0,20}слабые|как выглядит отклик|"
    r"из чего.{0,20}(?:оценк|скор)|"
    r"за что.{0,30}соответств)"
)
SCORE_REASON = re.compile(
    r"^(?:а )?почему (?:именно )?(?:(?:(?:у кандидата|у него|у нее) )?"
    r"(?:(?:так\w*|высок\w*|низк\w*|пограничн\w*) ){0,2}(?:оценк\w*|скор\w*|балл\w*|соответств\w*)|"
    r"(?:модель|catboost) (?:дала?|выда\w*|постави\w*|оцени\w*))\b"
)
POSITIVE_FACTORS = re.compile(
    r"(?:что (?:повысило|подняло|поддержало) оценку|что (?:за|в пользу)|"
    r"^(?:какие )?(?:плюсы|сильные стороны)$)"
)
NEGATIVE_FACTORS = re.compile(
    r"(?:что (?:снизило|понизило) оценку|где риски|^(?:какие )?(?:риски|минусы|слабые стороны)$)"
)
PAY_TOPIC = re.compile(r"(?:зарплат|вилк|оклад|ожидани|оплат|компенсац)")
PAY_COMPARISON = re.compile(r"(?:соотнос|сопостав|соглас|укладыв|вписыва|совпад|сравн|расход|выше|ниже|превыш|разниц)")
PAY_IMPACT = re.compile(r"(?:повлия|влияни|сказал|повыс|сниз|поднял).{0,45}(?:оценк|скор)")
CANDIDATE_PAY = re.compile(
    r"^(?:какие |каковы )?зарплатные ожидания(?: (?:кандидата|у (?:кандидата|него|нее)))?$"
)
CONFIRMED_SKILLS = re.compile(
    r"^(?:что (?:уже )?подтвердилось|какие навыки (?:уже )?подтверждены|какие требования (?:уже )?подтверждены)$"
)
SKILL_CHECK = re.compile(r"^(?:что уточнить по навыкам|каких навыков не хватает|какие навыки (?:надо|нужно) проверить)$")
GENERAL_CONDITIONS = re.compile(r"^(?:какие|каковы) условия(?: (?:по вакансии|вакансии|работы))?$")
WHY_FOLLOWUP = re.compile(r"^(?:а )?почему(?: так| такая оценка)?$")
EXPLICIT_DETAIL = re.compile(
    r"\b(?:инн|огрн|кпп|паспорт\w*|точн\w+ адрес\w*|контакт\w*|экзамен\w*|"
    r"дата (?:интервью|собеседования)|тестов\w+ задани\w*)\b"
)
DESCRIPTION_DUTIES = re.compile(
    r"^(?:задачи|обязанности|вам предстоит|предстоит|работа над|разработка|поддержка|"
    r"настройка|разрабатывать|поддерживать|настраивать|проектировать|участвовать)\b",
    re.IGNORECASE,
)


def _stems(words):
    russian = stemmer("russian")
    return [russian.stemWord(word) if CYRILLIC.fullmatch(word) else word for word in words]


TERM_ALIASES = {}
for group in TERM_GROUPS:
    canonical, *aliases = _stems(group.split())
    TERM_ALIASES.update(dict.fromkeys(aliases, canonical))


def _normalized(text):
    return text.casefold().replace("ё", "е")


def _terms(text, *, question=False):
    words = WORD.findall(_normalized(text))
    if question:
        words = [word for word in words if word not in QUERY_FILLER and not word.startswith(QUERY_CONTEXT)]
    return {TERM_ALIASES.get(stem, stem) for stem in _stems(words)}


def _scope(part):
    if CANDIDATE_REFERENCE.search(part) and not ROLE_REQUIREMENT.search(part):
        return "card"
    if re.fullmatch(r"(?:а )?(?:(?:какая|какой) )?(?:зарплата|оклад|вилка)", part):
        return "vacancy"
    if VACANCY_REFERENCE.search(part) and not re.search(r"\b(?:оценк\w*|порог\w*|шап|shap)\b", part):
        return "vacancy"
    return None


class ChatSessions:
    """Keep short-lived, opaque references to facts in a single web worker."""

    def __init__(self):
        self._sessions = OrderedDict()

    def _expire(self, now):
        while self._sessions:
            first = next(iter(self._sessions))
            if self._sessions[first][0] > now:
                break
            self._sessions.popitem(last=False)

    def add(self, facts):
        now = time.monotonic()
        self._expire(now)
        if len(self._sessions) >= MAX_CHAT_SESSIONS:
            self._sessions.popitem(last=False)
        token = token_urlsafe(24)
        self._sessions[token] = (now + CHAT_TTL_SECONDS, facts)
        return token

    def get(self, token):
        self._expire(time.monotonic())
        session = self._sessions.get(token)
        return session[1] if session else None


def _number(value):
    return f"{value:g}".replace(".", ",") if finite_number(value) else ""


def _percent(value):
    return f"{value:.2%}".replace(".", ",")


def _factor_text(factor):
    value = factor["value"]
    if factor["feature"] == "exp_gap" and value is not None:
        gap = round(value, 2)
        if gap:
            comparison = "ниже" if gap < 0 else "выше"
            return f"По данным модели опыт {comparison} минимума вакансии на {_number(abs(gap))} г."
    # Both the archived value and the friendly phrase refer to the same factor.
    return factor_phrases(factor["feature"], factor["label"], value)[0]


@dataclass(frozen=True)
class ChatContext:
    facts: dict
    missing_skills: tuple[str, ...]


def match_facts(card, vacancy, candidate=None):
    facts = {}
    candidate = candidate or {}

    def add(key, label, value, limit=1200):
        if (value := safe_text(value)) != "unknown":
            facts[key] = {"label": label, "text": value[:limit]}

    add("vacancy_title", "Должность в вакансии", card["vacancy_title"])
    add("vacancy_required_skills", "Обязательные навыки и требования", vacancy.get("required_skills"))
    add("vacancy_optional_skills", "Желательные навыки", vacancy.get("nice_to_have_skills"))
    for key, label in (
        ("grade", "Грейд"), ("city", "Город"), ("work_format", "Формат работы"),
        ("english", "Уровень английского"),
    ):
        add(f"vacancy_{key}", label, vacancy.get(key))
    if experience := _number(vacancy.get("experience_years")):
        add("vacancy_experience", "Требуемый опыт работы", f"Минимум {experience} лет.")
    salary_from = _number(vacancy.get("salary_from"))
    salary_to = _number(vacancy.get("salary_to"))
    bounds = [f"{label} {amount} тыс. ₽" for label, amount in (("от", salary_from), ("до", salary_to)) if amount]
    add("vacancy_salary", "Зарплата по вакансии", " ".join(bounds))
    # Keep only useful professional fields. Never retain the full resume in the chat.
    city, mode = explicit_preferences(candidate.get("resume") or "")
    location = safe_text(candidate.get("city") or city)
    if location.lower() not in ("нет", "-", "—", "не указан", "не указано"):
        add("candidate_city", "Город кандидата", location, 80)
    add("candidate_work_format", "Предпочитаемый формат работы",
        candidate.get("work_format") or candidate.get("desired_format") or mode, 30)
    add("candidate_english", "Английский в резюме", candidate.get("english") or candidate.get("english_level"), 40)
    relocation = candidate.get("relocation_ready")
    if relocation in (0, 1):
        add("candidate_relocation", "Готовность к переезду", "Да" if relocation else "Нет")
    description = safe_text(vacancy.get("description"))
    for index, excerpt in enumerate(re.split(r"\n+|(?<=[.!?])\s+(?=[А-ЯЁA-Z])", description)):
        label = "Обязанности по вакансии" if DESCRIPTION_DUTIES.match(excerpt.strip()) else "Описание вакансии"
        add(f"vacancy_description_{index}", label, excerpt)
    add("score", "Оценка модели", f"Вероятность пройти скрининг — {_percent(card['score'])}.")
    add("threshold", "Порог оценки", _percent(card["threshold"]))
    add("decision", "Статус оценки", DECISIONS[card["decision"]])
    for group, label in (("strengths", "Повысило оценку"), ("risks", "Снизило оценку")):
        for factor in sorted(card[group], key=lambda item: abs(item["shap"]), reverse=True):
            add(f"{group}_{factor['feature']}", label, _factor_text(factor))
    missing = ", ".join(card["missing_skills"])
    add(
        "skills_to_check", "Навыки для проверки",
        f"Предстоит подтвердить обязательные навыки: {missing}. "
        "В данных кандидата подтверждения для них пока нет." if missing else
        "В карточке нет разрывов по списку обязательных навыков.",
    )
    add("salary", "Зарплатные ожидания", card["salary_note"])
    if "salary" not in facts:
        expected = candidate.get("salary_krub")
        if finite_number(expected) and expected > 0:
            add("salary", "Зарплатные ожидания", f"{_number(expected)} тыс. ₽")
        elif finite_number(candidate.get("desired_salary")) and candidate["desired_salary"] > 0:
            add("salary", "Зарплатные ожидания", "Указаны в резюме. Сопоставимой вилки нет.")
    add("next_step", "Рекомендация карточки", card["recommendation"])
    return ChatContext(facts, tuple(card["missing_skills"]))


def _render_answer(facts, sections, unanswered, *, generated_by):
    used = {}
    blocks = []
    for heading, keys in sections:
        lines = []
        for key in keys:
            if key not in facts or key in used:
                continue
            fact = used[key] = facts[key]
            if (key == "score" or key.startswith(("strengths_", "risks_"))) and heading:
                lines.append(fact["text"])
            else:
                lines.append(f"{fact['label']} — {fact['text']}")
        if lines:
            blocks.append("\n".join([heading, *("• " + line for line in lines)]) if heading else "\n".join(lines))
    if not used:
        return {"answer": NO_ANSWER, "sources": [], "generated_by": "card"}
    for part in dict.fromkeys(unanswered):
        blocks.append(f"По части «{part.strip(' .?!')}» в данных пары недостаточно сведений.")
    return {"answer": "\n\n".join(blocks), "sources": list(used.values()), "generated_by": generated_by}


def _review_sections(query, facts):
    """Keep distinct directions of model evidence and screening checks visible."""
    if EXPLICIT_DETAIL.search(query):
        return None
    strengths = tuple(key for key in facts if key.startswith("strengths_"))
    risks = tuple(key for key in facts if key.startswith("risks_"))
    review = ["skills_to_check"]
    review.extend(key for key in (*strengths, *risks)
                  if key.endswith("_exp_gap") and "ниже минимума" in facts[key]["text"])
    if re.search(r"выше верхней|ниже нижней", facts.get("salary", {}).get("text", "")):
        review.append("salary")

    if PAY_TOPIC.search(query) and PAY_IMPACT.search(query):
        relevant = ("_salary_ratio", "_salary_krub")
        return [
            ("Что повысило оценку модели", tuple(key for key in strengths if key.endswith(relevant))),
            ("Что снизило оценку модели", tuple(key for key in risks if key.endswith(relevant))),
        ]
    if PAY_TOPIC.search(query) and PAY_COMPARISON.search(query):
        return [("Сравнение зарплаты и ожиданий", ("vacancy_salary", "salary"))]
    if CANDIDATE_PAY.fullmatch(query):
        return [("", ("salary",))]
    if query in ("что повлияло на оценку", "основные вклады в оценку"):
        limit = 2 if query == "основные вклады в оценку" else 3
        return [("Что повысило оценку модели", strengths[:limit]), ("Что снизило оценку модели", risks[:limit])]
    if MATCH_OVERVIEW.search(query) or SCORE_REASON.match(query):
        return [
            ("Итог по карточке", ("score", "threshold", "decision")),
            ("Что повысило оценку модели", strengths),
            ("Что снизило оценку модели", risks),
            ("Что сверить по требованиям", tuple(review)),
        ]
    if POSITIVE_FACTORS.search(query):
        return [("Что повысило оценку модели", strengths)]
    if NEGATIVE_FACTORS.search(query):
        return [("Что снизило оценку модели", risks), ("Что сверить по требованиям", tuple(review))]
    if CONFIRMED_SKILLS.fullmatch(query):
        coverage = tuple(key for key in (*strengths, *risks) if key.endswith("_req_coverage"))
        return [("Подтверждённое соответствие требованиям", coverage)]
    if SKILL_CHECK.fullmatch(query):
        return [("", ("skills_to_check",))]
    if GENERAL_CONDITIONS.fullmatch(query):
        return [("", VACANCY_CONDITIONS)]
    return None


def _focus_followup(query, history):
    if not history:
        return query, None
    previous = _normalized(history[-1]["question"]).rstrip(" .?!")
    if CANDIDATE_FOLLOWUP.fullmatch(query) or OPENING_FOLLOWUP.fullmatch(query):
        scope = _scope(query)
        if PAY_TOPIC.search(previous):
            return ("зарплатные ожидания у кандидата" if scope == "card" else "зарплата по вакансии"), scope
        return previous, scope
    if WHY_FOLLOWUP.fullmatch(query):
        if (
            MATCH_OVERVIEW.search(previous)
            or SCORE_REASON.match(previous)
            or previous in ("что повлияло на оценку", "основные вклады в оценку")
            or re.match(r"^(?:какая|какой|каков[а]?) (?:итогов\w* )?(?:оценк\w*|скор\w*|балл\w*)", previous)
        ):
            return "основные вклады в оценку", None
        if PAY_TOPIC.search(previous):
            return "как соотносится зарплата и ожидания", None
    return query, None


def _matching_facts(facts, terms, scope):
    matches = {}
    for key, fact in facts.items():
        source = "vacancy" if key.startswith("vacancy_") else "card"
        if scope in (None, source):
            matching = terms & _terms(fact["label"] + " " + fact["text"])
            if matching:
                matches[key] = matching
    # Prefer a complete fact. For a comparison, let several related facts
    # cover a part together instead of requiring a single verbatim match.
    complete = {key: matching for key, matching in matches.items() if matching == terms}
    if complete:
        return complete
    return matches if terms <= set().union(*matches.values()) else {}


def _select_sources(provider, facts, searches):
    allowed = dict.fromkeys(key for _, _, matches in searches for key in matches)
    if not allowed:
        return []
    numbered = dict(enumerate(allowed, start=1))
    fact_lines = "\n".join(f"{i}. {facts[key]['label']}. {facts[key]['text']}" for i, key in numbered.items())
    prompts = "\n".join(part for part, _, matches in searches if matches)
    context = f"Факты вакансии и карточки:\n{fact_lines}\n\nВопрос рекрутера: {prompts}"
    schema = {
        "type": "object",
        "properties": {
            "answerable": {"type": "boolean"},
            "sources": {"type": "array", "items": {"type": "integer", "enum": list(numbered)}, "maxItems": 8},
        },
        "required": ["answerable", "sources"],
        "additionalProperties": False,
    }
    proposed = provider.structured_reply(
        [
            {"role": "system", "content": PROMPT},
            {"role": "user", "content": context},
        ],
        "match_evidence", schema, max_tokens=120,
    )
    if not isinstance(proposed, dict) or proposed.get("answerable") is not True:
        return []
    ids = proposed.get("sources")
    if not isinstance(ids, list) or len(ids) > 8 or any(type(key) is not int or key not in numbered for key in ids):
        return []
    return [numbered[index] for index in dict.fromkeys(ids)]


def answer_question(provider, context, question, history):
    facts = context.facts
    query = " ".join(_normalized(question).split()).rstrip(" .?!")
    if not EXPLICIT_DETAIL.search(query) and not SKILL_CHECK.fullmatch(query):
        plan = interview_answer(provider, facts, context.missing_skills, query, history)
        if plan:
            return plan
    query, followup_scope = _focus_followup(query, history)
    parts = [part.strip(" ,.") for part in QUESTION_PARTS.split(query) if part.strip(" ,.")]
    sections, unanswered, searches = [], [], []
    for part in parts:
        about_candidate = followup_scope == "card" or re.search(r"\b(?:кандидат\w*|резюме|у него|у нее)\b", part)
        if about_candidate and not EXPLICIT_DETAIL.search(part) and "ваканси" not in part:
            fields = []
            if re.search(r"\b(?:город\w*|локаци\w*|расположени\w*|где живет|где находится)\b", part):
                fields.append("candidate_city")
            if re.search(r"\b(?:формат\w*|режим\w*)\b", part):
                fields.append("candidate_work_format")
            if fields:
                sections.append(("", fields))
                if any(key not in facts for key in fields):
                    unanswered.append(part)
                continue
        review = _review_sections(part, facts)
        if review is not None:
            if any(key in facts for _, keys in review for key in keys):
                sections.extend(review)
                if review[0][0] == "Сравнение зарплаты и ожиданий" and (
                    "vacancy_salary" not in facts or "salary" not in facts
                ):
                    unanswered.append("сравнение зарплаты и ожиданий")
            else:
                unanswered.append(part)
            continue
        terms = _terms(part, question=True)
        if not terms:
            unanswered.append(part)
            continue
        searches.append((part, terms, _matching_facts(facts, terms, followup_scope or _scope(part))))
    selected = _select_sources(provider, facts, searches)
    used_model = False
    for part, terms, matches in searches:
        keys = tuple(key for key in selected if key in matches)
        if terms <= set().union(*(matches[key] for key in keys)):
            sections.append(("", keys))
            used_model = True
        else:
            unanswered.append(part)
    return _render_answer(facts, sections, unanswered, generated_by="llm" if used_model else "card")
