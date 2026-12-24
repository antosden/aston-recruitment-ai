import unittest
from unittest.mock import Mock, patch
from uuid import uuid4

from fastapi.testclient import TestClient

from src.interview import _skills
from src.interview_topics import TOPICS
from src.recruiter_chat import NO_ANSWER, answer_question, match_facts
from src.resume_import import extract_candidate
from src.web import create_app


CANDIDATE = {"position": "Разработчик", "resume": "Разрабатывал сервисы на Python.", "skills": "Python"}
VACANCY = {
    "title": "Разработчик", "description": "Разработка API заказов.",
    "required_skills": "Python, PostgreSQL, Kafka", "city": "Москва", "work_format": "Гибрид",
    "english": "b2", "salary_from": 150, "salary_to": 230,
}
CASE = "Как бы вы проверили в PostgreSQL, что заказ сохранился только один раз?"


class InterviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.provider = Mock(is_local=True)
        cls.client = cls.enterClassContext(TestClient(create_app(provider=cls.provider)))
        cls.service = cls.client.app.state.service
        result = cls.client.post("/api/card/custom", json={"candidate": CANDIDATE, "vacancy": VACANCY}).json()
        cls.card, cls.token = result["card"], result["chat_id"]

    def ask(self, query, candidate, history=None, vacancy=VACANCY):
        context = match_facts(self.card, vacancy, candidate)
        return answer_question(Mock(structured_reply=Mock(return_value={})), context, query, history or [])

    def test_plan_orders_gaps_and_keeps_case_separate_from_facts(self):
        with patch.object(self.provider, "structured_reply", return_value={"question": CASE}) as reply:
            result = self.client.post("/api/card/chat", json={
                "chat_id": self.token, "question": "что уточнить не техинтервью",
            }).json()
        answer = result["answer"]
        self.assertEqual(result["generated_by"], "llm")
        for text in ("1. PostgreSQL", "2. Kafka", "3. Python", "В ответе ищите", CASE, "Что ещё уточнить",
                     "Какой формат работы", "Гибрид", "Из какого города", "Москва", "английский B2", "зарплаты"):
            self.assertIn(text, answer)
        self.assertNotIn(CASE, str(result["sources"]))
        self.assertGreaterEqual(answer.count("• "), 10)
        messages, name, _ = reply.call_args.args
        self.assertEqual(name, "interview_case")
        self.assertIn("PostgreSQL", messages[1]["content"])
        self.assertNotIn(CANDIDATE["resume"], messages[1]["content"])

    def test_confirmed_preferences_omit_redundant_questions(self):
        for mode in ("Гибрид", "Любой"):
            candidate = {**CANDIDATE, "city": "Мск", "work_format": mode, "salary_krub": 190, "english": "C1"}
            answer = self.ask("Какие вопросы задать на техническом собеседовании?", candidate)["answer"]
            self.assertIn("Техническое интервью", answer)
            self.assertNotIn("Что ещё уточнить", answer)
        candidate = {**CANDIDATE, "resume": "Город: Москва\nЖелаемый формат работы: гибрид\nPython"}
        answer = self.ask("Что спросить у кандидата?", candidate)["answer"]
        self.assertNotIn("Из какого города", answer)
        self.assertNotIn("Какой формат", answer)

    def test_location_format_conflicts_and_remote(self):
        candidate = {**CANDIDATE, "city": "Казань", "work_format": "Удаленно"}
        result = self.ask("Составь план интервью", candidate)["answer"]
        for text in ("Казань", "Москва", "Гибрид", "Удаленно", "переезд"):
            self.assertIn(text, result)
        remote = {**VACANCY, "work_format": "Удаленно"}
        result = self.ask("Что уточнить на техинтервью?", candidate, vacancy=remote)["answer"]
        for text in ("переезд", "в офис", "Какой формат", "Из какого города"):
            self.assertNotIn(text, result)
        self.assertIn("часового пояса", self.ask("Что спросить про город?", CANDIDATE, vacancy=remote)["answer"])

    def test_followups_and_unknown_technology(self):
        history = [{"question": "Что спросить на интервью?"}]
        answer = self.ask("А по Kafka?", CANDIDATE, history)["answer"]
        self.assertIn("Потребитель Kafka", answer)
        self.assertNotIn("PostgreSQL", answer)
        self.assertNotIn("Что ещё уточнить", answer)
        more = self.ask("А что ещё?", CANDIDATE, history + [{"question": "А по Kafka?"}])["answer"]
        self.assertIn("вместо Kafka", more)
        self.assertNotIn("Потребитель Kafka", more)
        self.assertIn("не указана", self.ask("А по Rust?", CANDIDATE, history)["answer"])
        self.assertEqual(self.ask("Когда интервью?", CANDIDATE, history)["answer"], NO_ANSWER)
        self.assertEqual(self.ask("Где живёт кандидат?", CANDIDATE)["answer"], NO_ANSWER)
        self.assertIn("Самара", self.ask("Где живёт кандидат?", {"city": "Самара"})["answer"])

    def test_unreliable_llm_does_not_replace_plan_or_invent_facts(self):
        context = match_facts(self.card, VACANCY, CANDIDATE)
        for reply in (TimeoutError(), {"question": "Кандидат уже работал с PostgreSQL."},
                      {"question": "Как бы вы использовали Kafka и PostgreSQL для тестирования?"},
                      {"question": "Как бы вы узнали возраст с помощью PostgreSQL?"}, None):
            provider = Mock()
            provider.structured_reply.side_effect = [reply]
            answer = answer_question(provider, context, "Что уточнить на интервью?", [])
            self.assertEqual(answer["generated_by"], "card")
            self.assertIn("EXPLAIN ANALYZE", answer["answer"])

    def test_catalogue_including_requirements_from_description(self):
        for row in self.service.vacancies.itertuples():
            context = match_facts(self.card, self.service.vacancy_version(row.vacancy_id)[1])
            required = _skills(context.facts)
            self.assertEqual(set(required), row.required_all, row.vacancy_id)
            for skill, _ in {**required, **_skills(context.facts, optional=True)}.values():
                self.assertIn(skill, TOPICS)
                self.assertEqual(len(TOPICS[skill]), 3)
        response = self.client.post("/api/card/custom", json={"candidate_id": "C03505", "vacancy_id": "V0005"})
        with patch.object(self.provider, "structured_reply", return_value={}):
            answer = self.client.post("/api/card/chat", json={
                "chat_id": response.json()["chat_id"], "question": "Что уточнить на техинтервью?",
            }).json()["answer"]
        for text in ("1. Ansible", "CI/CD", "Jenkins", "AWS", "410 тыс.", "390 тыс."):
            self.assertIn(text, answer)
        self.assertNotIn("Какой формат", answer)
        self.assertNotIn("Из какого города", answer)

    def test_archive_uses_original_preferences(self):
        archive = Mock()
        archive.get_match.return_value = {"card": self.card, "saved": {
            "vacancy": {"fields": VACANCY},
            "resume": {"fields": {"desired_format": "Офис", "city": "Пенза", "relocation_ready": 0}},
        }}
        with TestClient(create_app(service=self.service, provider=self.provider, archive=archive)) as client:
            token = client.get("/api/history/" + str(uuid4())).json()["chat_id"]
            answer = client.post("/api/card/chat", json={
                "chat_id": token, "question": "Что уточнить по городу и формату?",
            }).json()["answer"]
        self.assertIn("Пенза", answer)
        self.assertIn("без переезда", answer)
        self.assertIn("Офис", answer)
        self.assertNotIn("Техническое интервью", answer)

    def test_import_does_not_fill_in_a_default_preference(self):
        provider = Mock()
        provider.structured_reply.return_value = {"work_format": "Офис"}
        self.assertEqual(extract_candidate(provider, ["Python"])["work_format"], "")
        fields = extract_candidate(provider, ["Python", "Город: Уфа", "Формат работы: гибрид"])
        self.assertEqual((fields["city"], fields["work_format"]), ("Уфа", "Гибрид"))
        self.assertEqual(extract_candidate(provider, ["Формат: не офис"])["work_format"], "")
