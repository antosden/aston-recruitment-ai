import unittest
from io import BytesIO
from unittest.mock import patch
from zipfile import ZipFile

from fastapi.testclient import TestClient

from src.llm import ChatCompletions
from src.recruiter_chat import NO_ANSWER
from src.resume_import import DOCX_TYPE, MAX_UPLOAD_BYTES, PDF_TYPE
from src.web import create_app


def sample_docx():
    content = BytesIO()
    with ZipFile(content, "w") as archive:
        archive.writestr(
            "word/document.xml",
            '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
            "<w:body>"
            "<w:p><w:r><w:t>Senior Системный инженер</w:t></w:r></w:p>"
            "<w:tbl><w:tr><w:tc><w:p><w:r><w:t>Настраивал Linux и Docker.</w:t></w:r>"
            "</w:p></w:tc></w:tr></w:tbl>"
            "<w:p><w:r><w:t>Email: synthetic@example.invalid</w:t></w:r></w:p>"
            "</w:body></w:document>",
        )
    return content.getvalue()


class LocalLlmWebTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.provider = ChatCompletions("http://llm:8080/v1", "test", local_wording=True)
        cls.client = cls.enterClassContext(TestClient(create_app(provider=cls.provider)))

    def import_candidate(self):
        proposed = {
            "position": "Senior Системный инженер",
            "experience_lines": [2, 99],
            "skills": ["Linux", "Docker", "Ansible"],
        }
        with patch.object(self.provider, "structured_reply", return_value=proposed) as reply:
            response = self.client.post("/api/resume/extract", content=sample_docx(),
                                        headers={"Content-Type": DOCX_TYPE})
        self.assertEqual(response.status_code, 200, response.text)
        messages = reply.call_args.args[0]
        self.assertNotIn("synthetic@example.invalid", messages[1]["content"])
        return response.json()["candidate"]

    def test_imported_docx_fields_go_through_standard_scoring(self):
        candidate = self.import_candidate()
        self.assertEqual(candidate["resume"], "Настраивал Linux и Docker.")
        self.assertEqual(candidate["skills"], "Linux, Docker")
        self.assertIsNone(candidate["experience_years"])
        response = self.client.post("/api/card/custom", json={"candidate": candidate, "vacancy_id": "V0005"})
        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()
        self.assertRegex(result["card"]["candidate_id"], r"^C-LOCAL-")
        self.assertIn("ansible", result["card"]["missing_skills"])
        self.assertTrue(result["chat_id"])

    def test_chat_uses_the_run_and_vacancy_that_issued_its_token(self):
        pair = {
            "candidate_id": "C03505",
            "vacancy": {
                "title": "Инженер DevOps", "description": "Настраивать системы CI/CD.",
                "required_skills": "Ansible", "experience_years": 7,
            },
        }
        result = self.client.post("/api/card/custom", json=pair).json()
        proposed = {"answerable": True, "sources": [1], "answer": "Интервью пройдёт завтра."}
        with patch.object(self.provider, "structured_reply", return_value=proposed) as reply:
            response = self.client.post("/api/card/chat", json={
                "chat_id": result["chat_id"], "question": "Какие обязанности по вакансии?",
                "history": [{"question": "Когда интервью?", "answer": "Завтра в 10:00."}],
            })
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["sources"][0]["text"], pair["vacancy"]["description"])
        self.assertEqual(response.json()["answer"], "Обязанности по вакансии — Настраивать системы CI/CD.")
        context = reply.call_args.args[0][1]["content"]
        self.assertNotIn("Ansible", context)
        self.assertNotIn("Минимум", context)
        self.assertNotIn("Завтра", context)
        response = self.client.post("/api/card/chat", json={
            "chat_id": "X" * 32, "question": "Что спросить на интервью?",
        })
        self.assertEqual(response.status_code, 410)

    def test_chat_does_not_infer_facts_for_suggested_questions(self):
        result = self.client.post("/api/card/custom", json={
            "candidate_id": "C03505", "vacancy_id": "V0005",
        }).json()
        payload = {"chat_id": result["chat_id"], "question": "Что уточнить по навыкам?"}
        with patch.object(self.provider, "structured_reply") as reply:
            response = self.client.post("/api/card/chat", json=payload)
        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()
        self.assertIn("Предстоит подтвердить обязательные навыки: ansible.", data["answer"])
        self.assertEqual([fact["label"] for fact in data["sources"]], ["Навыки для проверки"])
        reply.assert_not_called()

    def test_missing_information_leaves_no_sources(self):
        result = self.client.post("/api/card/custom", json={
            "candidate_id": "C03505", "vacancy_id": "V0005",
        }).json()
        for question in (
            "Какой ИНН у компании?", "Какой точный адрес офиса?",
            "Каков общий опыт у кандидата?", "Почему комиссия поставила такую оценку?",
        ):
            with self.subTest(question=question), patch.object(self.provider, "structured_reply") as reply:
                response = self.client.post("/api/card/chat", json={
                    "chat_id": result["chat_id"], "question": question,
                    "history": [{"question": "Какая зарплата?", "answer": "ИНН 1234567890"}],
                })
                self.assertEqual(response.status_code, 200, response.text)
                self.assertEqual(response.json()["answer"], NO_ANSWER)
                self.assertEqual(response.json()["sources"], [])
                reply.assert_not_called()
        follow_up = self.client.post("/api/card/chat", json={
            "chat_id": result["chat_id"], "question": "А почему?",
            "history": [{"question": "Почему комиссия поставила такую оценку?"}],
        }).json()
        self.assertEqual(follow_up["answer"], NO_ANSWER)
        self.assertEqual(follow_up["sources"], [])

    def test_chat_explains_both_sides_of_a_high_score(self):
        result = self.client.post("/api/card/custom", json={
            "candidate_id": "C03505", "vacancy_id": "V0005",
        }).json()
        response = self.client.post("/api/card/chat", json={
            "chat_id": result["chat_id"], "question": "Насколько кандидат подходит и где риски?",
        })
        self.assertEqual(response.status_code, 200, response.text)
        answer = response.json()["answer"]
        for expected in (
            "91,01%", "Что повысило оценку модели", "Что снизило оценку модели",
            "подтверждено 83,3% обязательных навыков", "ниже минимума вакансии", "ansible",
            "Ожидания выше верхней границы",
        ):
            self.assertIn(expected, answer)
        follow_up = self.client.post("/api/card/chat", json={
            "chat_id": result["chat_id"], "question": "А почему?",
            "history": [{"question": "Насколько кандидат подходит и где риски?"}],
        }).json()
        self.assertIn("Что повысило оценку модели", follow_up["answer"])
        self.assertIn("Что снизило оценку модели", follow_up["answer"])
        self.assertNotIn("Итог по карточке", follow_up["answer"])
        why_model = self.client.post("/api/card/chat", json={
            "chat_id": result["chat_id"], "question": "Почему модель поставила такую оценку?",
        }).json()
        self.assertIn("Что повысило оценку модели", why_model["answer"])
        self.assertIn("Что снизило оценку модели", why_model["answer"])

    def test_chat_compares_budget_with_expectations(self):
        result = self.client.post("/api/card/custom", json={
            "candidate_id": "C03505", "vacancy_id": "V0005",
        }).json()
        response = self.client.post("/api/card/chat", json={
            "chat_id": result["chat_id"],
            "question": "Как зарплата вакансии соотносится с ожиданиями кандидата?",
        })
        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()
        self.assertEqual([fact["label"] for fact in data["sources"]], [
            "Зарплата по вакансии", "Зарплатные ожидания",
        ])
        self.assertIn("390 тыс. ₽", data["answer"])
        self.assertIn("410 тыс. ₽", data["answer"])
        follow_up = self.client.post("/api/card/chat", json={
            "chat_id": result["chat_id"], "question": "А у кандидата?",
            "history": [{"question": "Какая зарплата по вакансии?"}],
        }).json()
        self.assertEqual([fact["label"] for fact in follow_up["sources"]], ["Зарплатные ожидания"])
        self.assertIn("410 тыс. ₽", follow_up["answer"])

    def test_chat_returns_supported_part_of_a_mixed_question(self):
        result = self.client.post("/api/card/custom", json={
            "candidate_id": "C03505", "vacancy_id": "V0005",
        }).json()
        proposed = {"answerable": True, "sources": [1]}
        with patch.object(self.provider, "structured_reply", return_value=proposed) as reply:
            response = self.client.post("/api/card/chat", json={
                "chat_id": result["chat_id"], "question": "Какая зарплата по вакансии и какой ИНН?",
            })
        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()
        self.assertEqual([fact["label"] for fact in data["sources"]], ["Зарплата по вакансии"])
        self.assertIn("от 280 тыс. ₽ до 390 тыс. ₽", data["answer"])
        self.assertIn("недостаточно сведений", data["answer"])
        self.assertNotIn("инн", reply.call_args.args[0][1]["content"].lower())

    def test_abstention_and_unavailable_source_ids_never_display_evidence(self):
        result = self.client.post("/api/card/custom", json={
            "candidate_id": "C03505", "vacancy_id": "V0005",
        }).json()
        for proposed in (
            {"answerable": False, "sources": [1]},
            {"answerable": True, "sources": [999]},
            {"answerable": True, "sources": []},
        ):
            with self.subTest(proposed=proposed), patch.object(self.provider, "structured_reply", return_value=proposed):
                response = self.client.post("/api/card/chat", json={
                    "chat_id": result["chat_id"], "question": "Какой формат работы?",
                })
                self.assertEqual(response.status_code, 200, response.text)
                self.assertEqual(response.json()["answer"], NO_ANSWER)
                self.assertEqual(response.json()["sources"], [])

    def test_invalid_uploads_fail_before_inference(self):
        with patch.object(self.provider, "structured_reply") as reply:
            invalid = (
                (b"", PDF_TYPE, 400),
                (b"not a document", DOCX_TYPE, 422),
                (b"not a PDF", PDF_TYPE, 422),
                (b"text", "text/plain", 415),
                (iter([b" " * MAX_UPLOAD_BYTES, b" "]), PDF_TYPE, 413),
            )
            for content, content_type, status in invalid:
                with self.subTest(content_type=content_type, status=status):
                    response = self.client.post("/api/resume/extract", content=content,
                                                headers={"Content-Type": content_type})
                    self.assertEqual(response.status_code, status, response.text)
            reply.assert_not_called()

    def test_external_provider_cannot_enable_private_workflows(self):
        provider = ChatCompletions("https://example.invalid/v1", "test", local_wording=True)
        with TestClient(create_app(service=self.client.app.state.service, provider=provider)) as client:
            self.assertFalse(client.get("/api/catalog").json()["local_llm"])
            self.assertEqual(client.post("/api/resume/extract").status_code, 503)
            self.assertEqual(client.post("/api/card/chat").status_code, 503)
