"""Optional Chat Completions adapter. The local demo works without a provider."""

import json
import os
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener, urlopen

from .card import FACTOR_GROUPS, RECOMMENDATIONS, factor_phrases, validate_card

SYSTEM_PROMPT = """Ты готовишь карточку для рекрутера. Верни один JSON-объект по форме card
версии 1.0, со всеми её полями и без Markdown. Сохрани факты, идентификаторы, оценку,
порог, статус, список навыков, зарплатную заметку и все численные вклады SHAP.
В strengths и risks можешь поменять порядок факторов внутри каждой своей группы.
Для summary и recommendation используй только варианты из allowed для указанного
фактора или рекомендации. Не добавляй выводы, которых нет в исходных данных.
Знак SHAP описывает направление вклада в выход модели CatBoost до калибровки.
Не используй защищённые признаки. Оставляй unknown и null там, где нет данных.
Укажи generated_by: llm. Решение по отклику принимает рекрутер."""

WORDING_PROMPT = """Выбери понятные формулировки для карточки рекрутера.
В каждой группе содержатся списки вариантов текста. Для каждого списка верни
индекс выбранного варианта, начиная с нуля. Сохрани порядок и число списков.
Для факторов предпочитай короткое объяснение, для рекомендации — ясное действие.
Верни один JSON-объект с массивами индексов по группам."""


def messages_for_card(card):
    allowed = {
        group: {
            item["feature"]: factor_phrases(item["feature"], item["label"], item["value"])
            for item in card[group]
        }
        for group in FACTOR_GROUPS
    }
    allowed["recommendation"] = RECOMMENDATIONS[card["decision"]]
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": json.dumps({"card": card, "allowed": allowed},
                                               ensure_ascii=False, allow_nan=False)},
    ]


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class ChatCompletions:
    def __init__(self, base_url, model, api_key=None, *, local_wording=False):
        parsed = urlsplit(base_url)
        loopback = parsed.hostname in {"localhost", "127.0.0.1", "::1"}
        runner_host = local_wording and parsed.hostname == "llm"
        valid_scheme = parsed.scheme == "https" or (parsed.scheme == "http" and (loopback or runner_host))
        if not valid_scheme or not parsed.hostname or parsed.query or parsed.fragment or parsed.username:
            raise ValueError("Укажите HTTPS-адрес API или локальный HTTP-адрес.")
        if not model.strip():
            raise ValueError("Укажите модель в RECRUITMENT_LLM_MODEL.")
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self.api_key = api_key
        self.local_wording = local_wording
        self.is_local = loopback or runner_host
        self._local_opener = build_opener(ProxyHandler({}), NoRedirect()) if self.is_local else None

    @classmethod
    def from_env(cls):
        runner_url = os.getenv("RECRUITMENT_LOCAL_LLM_BASE_URL")
        if runner_url:
            return cls(runner_url, os.getenv("RECRUITMENT_LOCAL_LLM_MODEL", ""), local_wording=True)
        return cls(
            os.getenv("RECRUITMENT_LLM_BASE_URL", "https://api.openai.com/v1"),
            os.getenv("RECRUITMENT_LLM_MODEL", ""),
            os.getenv("RECRUITMENT_LLM_API_KEY"),
        )

    def __call__(self, messages):
        if self.local_wording:
            payload = json.loads(messages[1]["content"])
            return self._select_wording(payload["card"], payload["allowed"])
        return self._request(messages, {"type": "json_object"})

    def _select_wording(self, card, allowed):
        options = {
            group: [allowed[group][item["feature"]] for item in card[group]]
            for group in FACTOR_GROUPS if card[group]
        }
        options["recommendation"] = [allowed["recommendation"]]
        schema = {
            "type": "object",
            "properties": {
                group: {
                    "type": "array", "items": {"type": "integer", "enum": [0, 1]},
                    "minItems": len(items), "maxItems": len(items),
                }
                for group, items in options.items()
            },
            "required": list(options),
            "additionalProperties": False,
        }
        choices = self._request(
            [
                {"role": "system", "content": WORDING_PROMPT},
                {"role": "user", "content": json.dumps(options, ensure_ascii=False)},
            ],
            {"type": "json_schema", "json_schema": {"name": "wording", "schema": schema}},
            max_tokens=96,
        )
        if not isinstance(choices, dict) or choices.keys() != options.keys():
            raise ValueError("LLM вернула неполный набор формулировок.")
        selected = {}
        for group, items in options.items():
            indices = choices[group]
            if not isinstance(indices, list) or len(indices) != len(items):
                raise ValueError("LLM вернула неверное число формулировок.")
            if any(type(index) is not int or index not in (0, 1) for index in indices):
                raise ValueError("LLM вернула неизвестный вариант формулировки.")
            selected[group] = [variants[index] for variants, index in zip(items, indices)]

        result = {**card, "recommendation": selected["recommendation"][0], "generated_by": "llm"}
        for group in FACTOR_GROUPS:
            result[group] = [
                {**item, "summary": summary} for item, summary in zip(card[group], selected.get(group, ()))
            ]
        return result

    def structured_reply(self, messages, name, schema, *, max_tokens):
        """Send private inputs to the local model over a direct connection."""
        if self._local_opener is None:
            raise ValueError("Для этой операции нужна локальная LLM.")
        return self._request(
            messages, {"type": "json_schema", "json_schema": {"name": name, "schema": schema}},
            max_tokens=max_tokens, opener=self._local_opener.open, timeout=120,
        )

    def _request(self, messages, response_format, *, max_tokens=None, opener=None, timeout=None):
        payload = {
            "model": self.model,
            "messages": messages,
            "response_format": response_format,
        }
        if max_tokens is not None:
            payload.update(max_tokens=max_tokens, temperature=0)
        request = Request(self.url, json.dumps(payload).encode("utf-8"),
                          {"Content-Type": "application/json"}, method="POST")
        if self.api_key:
            request.add_unredirected_header("Authorization", f"Bearer {self.api_key}")
        open_request = opener or urlopen
        with open_request(request, timeout=timeout or (45 if self.local_wording else 15)) as response:
            body = json.loads(response.read(256 * 1024))
        return json.loads(body["choices"][0]["message"]["content"])


def generate_card(reference, provider):
    """Return a validated card and, on fallback, a status message for the caller."""
    try:
        proposed = provider(messages_for_card(reference))
    except (OSError, ValueError, TypeError, KeyError, IndexError):
        return reference, "LLM не ответила или вернула некорректный JSON. Показана локальная карточка."
    if validate_card(proposed, reference) or proposed["generated_by"] != "llm":
        return reference, "Ответ LLM не прошёл валидацию. Показана локальная карточка."
    return proposed, None
