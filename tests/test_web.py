import os
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from src.web import create_app, create_container_app


class WebTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.dict(os.environ, {"RECRUITMENT_LLM_ENABLED": "0"}):
            app = create_container_app()
        cls.client = cls.enterClassContext(TestClient(app))

    def test_inference_container_only_serves_the_api(self):
        self.assertEqual(self.client.get("/healthz").json(), {"status": "ok"})
        self.assertEqual(self.client.get("/").status_code, 404)
        self.assertEqual(self.client.get("/app.js").status_code, 404)

    def test_standalone_browser_assets(self):
        app = create_app(service=self.client.app.state.service)
        with TestClient(app) as standalone:
            for path, content_type in (
                ("/", "text/html"), ("/card", "text/html"), ("/examples", "text/html"),
                ("/architecture", "text/html"), ("/app.css", "text/css"), ("/app.js", "text/javascript"),
            ):
                with self.subTest(path=path):
                    response = standalone.get(path)
                    self.assertEqual(response.status_code, 200)
                    self.assertTrue(response.headers["content-type"].startswith(content_type))
                    self.assertEqual(response.headers["cache-control"], "no-store")
                    self.assertTrue(response.content)

    def test_catalogue_and_threshold_selection(self):
        catalog = self.client.get("/api/catalog").json()
        self.assertTrue(catalog["examples"])
        pair = {"candidate_id": " c03420 ", "vacancy_id": "v0137"}
        for strict, threshold, decision in (
            (False, "f1", "borderline"), (True, "strict", "not_match"),
        ):
            with self.subTest(strict=strict):
                response = self.client.post("/api/card", json={**pair, "strict": strict})
                self.assertEqual(response.status_code, 200)
                card = response.json()["card"]
                self.assertEqual(card["threshold"], catalog["thresholds"][threshold])
                self.assertEqual(card["decision"], decision)
                self.assertEqual(card["generated_by"], "template")

    def test_one_off_evaluation(self):
        pair = {
            "candidate": {"position": "Python-разработчик", "resume": "Писал API на Python.", "skills": "Python"},
            "vacancy": {"title": "Python-разработчик", "description": "Разработка API.", "required_skills": "Python"},
        }
        with patch.dict(os.environ, {"RECRUITMENT_LLM_ENABLED": "1"}):
            with patch("src.web.ChatCompletions.from_env") as from_env:
                app = create_container_app()
        from_env.assert_called_once_with()
        provider = from_env.return_value
        provider.return_value = None
        with TestClient(app) as client:
            cases = (
                (pair, r"^C-LOCAL-", r"^V-LOCAL-"),
                ({"candidate_id": " c03505 ", "vacancy": pair["vacancy"]}, r"^C03505$", r"^V-LOCAL-"),
                ({"candidate": pair["candidate"], "vacancy_id": "v0005"}, r"^C-LOCAL-", r"^V0005$"),
            )
            for payload, candidate_id, vacancy_id in cases:
                with self.subTest(candidate_id=candidate_id, vacancy_id=vacancy_id):
                    response = client.post("/api/card/custom", json=payload)
                    self.assertEqual(response.status_code, 200, response.text)
                    result = response.json()
                    self.assertRegex(result["card"]["candidate_id"], candidate_id)
                    self.assertRegex(result["card"]["vacancy_id"], vacancy_id)
                    self.assertEqual(result["card"]["generated_by"], "template")
                    self.assertIsNone(result["notice"])
            provider.assert_not_called()

            response = client.post("/api/card", json={"candidate_id": "C03505", "vacancy_id": "V0005"})
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()["card"]["generated_by"], "template")
            self.assertTrue(response.json()["notice"])
            provider.assert_called_once()

    def test_invalid_requests_use_the_json_error_contract(self):
        cases = (
            ("/api/card", {"content": b"{}"}, 415),
            ("/api/card", {"json": {"strict": "false"}}, 400),
            ("/api/card", {"json": {"candidate_id": "UNKNOWN", "vacancy_id": "V0001"}}, 404),
            ("/api/card/custom", {"json": {"candidate": {}, "vacancy": {}}}, 400),
            ("/api/card/custom", {"json": {"candidate_id": "C03505", "candidate": {}, "vacancy_id": "V0005"}}, 400),
            ("/api/card/custom", {"json": {"candidate_id": "C03505"}}, 400),
            ("/api/card/custom", {"json": {"candidate": {}, "vacancy_id": "UNKNOWN"}}, 404),
        )
        for path, request_args, status in cases:
            with self.subTest(path=path, status=status):
                response = self.client.post(path, **request_args)
                self.assertEqual(response.status_code, status)
                self.assertTrue(response.json()["error"])

    def test_streamed_requests_are_limited_without_content_length(self):
        response = self.client.post(
            "/api/card", content=iter([b" " * 2048, b"{}"]),
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(response.status_code, 400)
        self.assertIn("размер", response.json()["error"])
