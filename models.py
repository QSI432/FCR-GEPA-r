"""Frozen chat endpoints, output validation and visible-token accounting."""

import json
import os
from functools import cached_property
from urllib.parse import urlsplit

from openai import OpenAI

DEFAULTS = {
    "tutor": ("Qwen/Qwen3-8B", "http://localhost:8000/v1", 0.2),
    "student": ("Qwen/Qwen3-32B", "http://localhost:8001/v1", 0.6),
    "judge": ("gpt-4.1", "https://api.openai.com/v1", 0.0),
    "proposer": ("gpt-4.1-mini", "https://api.openai.com/v1", 0.7),
}


def string_field(name):
    def validate(value):
        if not isinstance(value[name], str) or not value[name].strip():
            raise ValueError(f"Expected nonempty {name}")
        return value

    return validate


class Models:
    def __init__(self):
        self.endpoints = {}
        self.usage = {}
        for role, (model, url, temp) in DEFAULTS.items():
            prefix = "FCR_" + role.upper() + "_"
            url = os.getenv(prefix + "URL", url)
            official = urlsplit(url).hostname == "api.openai.com"
            key = os.getenv(prefix + "KEY") or (
                os.getenv("OPENAI_API_KEY") if official else "local"
            )
            self.endpoints[role] = dict(
                model=os.getenv(prefix + "MODEL", model),
                url=url,
                temperature=temp,
                official=official,
                key=key,
            )
        self.clients = {}

    def public_config(self):
        return {
            r: {k: e[k] for k in ("model", "temperature")}
            for r, e in self.endpoints.items()
        }

    def ask(self, role, system, payload, seed, validate=None, temperature=None):
        endpoint = self.endpoints[role]
        if role not in self.clients:
            self.clients[role] = OpenAI(
                base_url=endpoint["url"],
                api_key=endpoint["key"],
                timeout=120.0,
                max_retries=3,
            )
        messages = [
            {"role": "system", "content": system + " Output a single JSON object."},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ]
        options = {}
        if not endpoint["official"] and "qwen3" in endpoint["model"].lower():
            options["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
        for attempt in range(3):
            result = self.clients[role].chat.completions.create(
                model=endpoint["model"],
                messages=messages,
                temperature=endpoint["temperature"]
                if temperature is None
                else temperature,
                seed=(seed + attempt) % 2147483647,
                top_p=0.95,
                max_tokens=512,
                response_format={"type": "json_object"},
                **options,
            )
            if result.usage:
                self.usage[role] = (
                    self.usage.get(role, 0) + result.usage.completion_tokens
                )
            try:
                value = json.loads(result.choices[0].message.content or "")
                if not isinstance(value, dict):
                    raise ValueError("Expected JSON object")
                return validate(value) if validate else value
            except (KeyError, TypeError, ValueError, IndexError) as exc:
                if attempt == 2:
                    raise ValueError(
                        f"{role} returned invalid structured output: {exc}"
                    ) from exc
                messages.append(
                    {
                        "role": "user",
                        "content": f"Regenerate the requested JSON. Validation error: {exc}.",
                    }
                )

    @cached_property
    def tokenizer(self):
        model = self.endpoints["tutor"]["model"]
        if self.endpoints["tutor"]["official"]:
            import tiktoken

            return tiktoken.encoding_for_model(model)
        from transformers import AutoTokenizer

        revisions = {
            "Qwen/Qwen3-8B": "b968826d9c46dd6066d109eabc6255188de91218",
            "meta-llama/Llama-3.1-8B-Instruct": "0e9e39f249a16976918f6564b8830bc894c89659",
        }
        return AutoTokenizer.from_pretrained(
            os.getenv("FCR_TOKENIZER", model),
            revision=os.getenv("FCR_TUTOR_REVISION") or revisions.get(model),
        )

    def visible_tokens(self, reply):
        if self.endpoints["tutor"]["official"]:
            return len(self.tokenizer.encode(reply, disallowed_special=()))
        return len(self.tokenizer.encode(reply, add_special_tokens=False))
