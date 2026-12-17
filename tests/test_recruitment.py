import copy
import json
import unittest
from unittest.mock import patch

from src.card import decision_for, salary_note, validate_card
from src.custom_pair import InvalidCustomPair
from src.llm import ChatCompletions, generate_card
from src.service import OUTPUTS, RecruitmentService, UnknownPair


class RecruitmentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.service = RecruitmentService()
        cls.samples = json.loads((OUTPUTS / "sample_cards.json").read_text(encoding="utf-8"))
        cls.reference = cls.samples["demo"][0]

    def test_examples_are_reproducible(self):
        cases = self.samples["demo"] + [item["card"] for item in self.samples["quantiles"]]
        for expected in cases:
            with self.subTest(candidate=expected["candidate_id"], vacancy=expected["vacancy_id"]):
                actual, notice = self.service.score(expected["candidate_id"], expected["vacancy_id"])
                self.assertIsNone(notice)
                self.assertEqual(validate_card(actual, expected), [])
                self.assertTrue(all(factor["shap"] > 0 for factor in actual["strengths"]))
                self.assertTrue(all(factor["shap"] < 0 for factor in actual["risks"]))

    def test_validator_rejects_unconfirmed_fields(self):
        examples = (
            ("missing_skills", ["выдуманный навык"], "missing_skills"),
            ("score", 1.5, "score"),
            ("score", float("nan"), "score"),
            ("score", True, "score"),
            ("score", 10 ** 400, "score"),
            ("recommendation", "Уточнить возраст кандидата.", "защищённого"),
            ("decision", "not_match", "decision"),
        )
        for field, value, error_fragment in examples:
            with self.subTest(field=field, fragment=error_fragment):
                card = {**self.reference, field: value}
                self.assertTrue(any(error_fragment in e for e in validate_card(card, self.reference)))

    def test_validator_rejects_invented_experience_and_modified_shap(self):
        for update in ({"summary": "У кандидата семь лет руководящего опыта."}, {"shap": 5.0}):
            card = copy.deepcopy(self.reference)
            card["strengths"][0].update(update)
            self.assertTrue(validate_card(card, self.reference))

    def test_decision_boundaries(self):
        threshold = self.service.threshold
        self.assertEqual(decision_for(0.75, threshold), "strong_match")
        self.assertEqual(decision_for(threshold, threshold), "match")
        self.assertEqual(decision_for(0.7 * threshold, threshold), "borderline")
        self.assertEqual(decision_for(0, threshold), "not_match")

    def test_salary_ranges(self):
        for amounts, phrase in (
            ((100, 120, 200), "ниже"),
            ((210, 120, 200), "выше"),
            ((120, 120, 200), "в пределах"),
            ((110, float("nan"), 200), "верхнюю границу"),
            ((150, 100, float("nan")), "нижней границы"),
            ((float("nan"), 120, 200), "unknown"),
            ((150, 200, 120), "unknown"),
        ):
            with self.subTest(amounts=amounts):
                self.assertIn(phrase, salary_note(*amounts))

    def test_unknown_ids(self):
        with self.assertRaisesRegex(UnknownPair, "Кандидат"):
            self.service.score("UNKNOWN", "V0001")
        with self.assertRaisesRegex(UnknownPair, "Вакансия"):
            self.service.score("C00023", "UNKNOWN")

    def test_strict_mode_uses_saved_threshold(self):
        pair = self.reference["candidate_id"], self.reference["vacancy_id"]
        card, _ = self.service.score(*pair, strict=True)
        self.assertEqual(card["threshold"], self.service.strict_threshold)
        self.assertEqual(card["score"], self.reference["score"])

    def test_custom_pair_uses_the_model_with_missing_optional_fields(self):
        candidate = {
            "position": "Python-разработчик",
            "resume": "Разрабатывал REST API на Python, писал тесты.",
            "skills": "Python",
        }
        vacancy = {
            "title": "Python-разработчик",
            "description": "Сопровождение сервиса на Python.",
            "required_skills": "python\nTemporal",
        }
        card, notice = self.service.score_custom(candidate, vacancy, strict=True)
        self.assertIsNone(notice)
        self.assertEqual(validate_card(card, card), [])
        self.assertEqual(card["threshold"], self.service.strict_threshold)
        self.assertEqual(card["missing_skills"], ["temporal"])
        self.assertEqual(card["salary_note"], "unknown")
        self.assertEqual(card["generated_by"], "template")

    def test_custom_pair_checks_fields_before_inference(self):
        candidate = {"position": "Python-разработчик", "resume": "Писал сервисы на Python."}
        vacancy = {"title": "Python-разработчик", "description": "Разработка API.", "required_skills": "Python"}
        cases = (
            (candidate, {**vacancy, "required_skills": " , ; "}, "навык"),
            ({**candidate, "experience_years": -1}, vacancy, "Опыт кандидата"),
            ({**candidate, "resume": "Возраст 30 лет"}, vacancy, "профессиональные сведения"),
            (candidate, {**vacancy, "salary_from": 250, "salary_to": 200}, "граница"),
        )
        for candidate_data, vacancy_data, expected in cases:
            with self.subTest(expected=expected):
                with self.assertRaisesRegex(InvalidCustomPair, expected):
                    self.service.score_custom(candidate_data, vacancy_data)

    def test_provider_can_reorder_and_choose_approved_text(self):
        def provider(messages):
            payload = json.loads(messages[1]["content"])
            card, allowed = payload["card"], payload["allowed"]
            card["strengths"].reverse()
            first = card["strengths"][0]
            first["summary"] = allowed["strengths"][first["feature"]][1]
            card["generated_by"] = "llm"
            return card

        card, notice = generate_card(self.reference, provider)
        self.assertIsNone(notice)
        self.assertEqual(card["generated_by"], "llm")
        self.assertEqual(card["strengths"][0]["feature"], self.reference["strengths"][-1]["feature"])

    def test_provider_invalid_response_and_timeout_use_template(self):
        def timeout(_):
            raise TimeoutError

        def invented_skill(_):
            return {**self.reference, "missing_skills": ["unknown technology"], "generated_by": "llm"}

        def malformed_json(_):
            return json.loads("{")

        for provider in (timeout, invented_skill, malformed_json, lambda _: None):
            card, notice = generate_card(self.reference, provider)
            self.assertEqual(card, self.reference)
            self.assertTrue(notice)

    @patch("src.llm.urlopen")
    def test_chat_completion_http_contract(self, urlopen):
        response = {"choices": [{"message": {"content": json.dumps({"generated_by": "llm"})}}]}
        urlopen.return_value.__enter__.return_value.read.return_value = json.dumps(response).encode()
        client = ChatCompletions("http://127.0.0.1:8080/v1", "demo", "test-token")
        data = client([{"role": "system", "content": "JSON"}])
        request = urlopen.call_args.args[0]
        self.assertEqual(data, {"generated_by": "llm"})
        self.assertEqual(request.full_url, "http://127.0.0.1:8080/v1/chat/completions")
        self.assertEqual(request.get_header("Authorization"), "Bearer test-token")
        self.assertEqual(json.loads(request.data)["response_format"], {"type": "json_object"})

    @patch("src.llm.urlopen")
    def test_local_llm_changes_only_approved_wording(self, urlopen):
        client = ChatCompletions("http://llm:8080/v1", "demo", local_wording=True)
        choices = {
            "strengths": [1] * len(self.reference["strengths"]),
            "risks": [0] * len(self.reference["risks"]),
            "recommendation": [1],
        }
        for recommendation in (1, 7):
            with self.subTest(recommendation=recommendation):
                choices["recommendation"] = [recommendation]
                response = {"choices": [{"message": {"content": json.dumps(choices)}}]}
                urlopen.return_value.__enter__.return_value.read.return_value = json.dumps(response).encode()
                card, notice = generate_card(self.reference, client)
                if recommendation == 1:
                    self.assertIsNone(notice)
                    self.assertEqual(card["generated_by"], "llm")
                    self.assertNotEqual(card["recommendation"], self.reference["recommendation"])
                    self.assertEqual(validate_card(card, self.reference), [])
                else:
                    self.assertEqual(card, self.reference)
                    self.assertTrue(notice)
        request = urlopen.call_args.args[0]
        payload = json.loads(request.data)
        self.assertEqual(payload["response_format"]["type"], "json_schema")
        self.assertNotIn(self.reference["candidate_id"], payload["messages"][1]["content"])


if __name__ == "__main__":
    unittest.main()
