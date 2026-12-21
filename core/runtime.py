"""ModelProvider implementations (offline deterministic + stdlib OpenAI-compatible) and EffectHandlers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import json
import os
import re
from typing import Any, Callable
import urllib.error
import urllib.request

from core.errors import MnemoRuntimeError


class BaseModelProvider(ABC):
    """Abstract interface for plugging real LLMs or deterministic offline providers into Mnemo."""

    @abstractmethod
    def invoke(
        self,
        *,
        agent_name: str,
        method: str,
        prompt: str,
        context: dict[str, Any],
    ) -> Any:
        ...


@dataclass
class ProviderInvocation:
    agent_name: str
    method: str
    prompt: str
    context_summary: dict[str, Any]
    response: Any


class DeterministicOfflineProvider(BaseModelProvider):
    """Zero-network deterministic model provider for offline verification and tests.

    Records every live invocation (prompt, agent, method, response) so unit and E2E tests
    can verify:
    - Out-of-band provenance never leaks into prompts
    - Stripped blind-review fields never leak into prompts
    - Suspended workflows do NOT re-invoke completed agents on resume
    """

    def __init__(
        self,
        *,
        custom_responses: dict[tuple[str, str], Callable[[str, dict[str, Any]], Any]] | None = None,
    ) -> None:
        self.custom_responses = dict(custom_responses or {})
        self.call_log: list[ProviderInvocation] = []

    @property
    def invocation_count(self) -> int:
        return len(self.call_log)

    def count_for(self, agent_name: str, method: str | None = None) -> int:
        return sum(
            1
            for c in self.call_log
            if c.agent_name == agent_name and (method is None or c.method == method)
        )

    @property
    def last_prompt(self) -> str:
        return self.call_log[-1].prompt if self.call_log else ""

    def invoke(
        self,
        *,
        agent_name: str,
        method: str,
        prompt: str,
        context: dict[str, Any],
    ) -> Any:
        handler = self.custom_responses.get((agent_name, method))
        if handler is not None:
            resp = handler(prompt, context)
        elif method == "verify":
            snap_hash = str(context.get("state_hash", ""))[:12]
            resp = {
                "verdict": "approved",
                "reviewer": agent_name,
                "checked_hash": snap_hash,
                "notes": f"{agent_name} verified snapshot {snap_hash} under pinned rules",
            }
        elif method == "extract":
            resp = self._offline_extract(prompt, context)
        elif method in ("propose", "draft"):
            goal = context.get("goal") or "task"
            resp = f"{agent_name}::proposal({goal})"
        else:
            snippet = prompt.splitlines()[0][:60] if prompt else "empty-view"
            resp = f"{agent_name}.{method}:ok[{snippet}]"

        self.call_log.append(
            ProviderInvocation(
                agent_name=agent_name,
                method=method,
                prompt=prompt,
                context_summary={
                    k: v
                    for k, v in context.items()
                    if k in ("state_version", "state_hash", "rule_version", "goal", "stripped_fields")
                },
                response=resp,
            )
        )
        return resp

    @staticmethod
    def _offline_extract(prompt: str, context: dict[str, Any]) -> dict[str, Any]:
        """Deterministic offline structured memory extractor for tests and offline examples."""
        fact_fields: list[str] = list(context.get("fact_fields") or ["topic", "detail"])
        fact_keys: list[str] = list(context.get("fact_keys") or [fact_fields[0]])
        lesson_fields: list[str] = list(context.get("lesson_fields") or [])
        sdate = str(context.get("session_date") or "")
        active_facts: list[dict[str, Any]] = list(context.get("active_facts") or [])
        active_by_key = {
            str(f.get(fact_keys[0], "")).strip().lower(): str(f.get("node_id", ""))
            for f in active_facts
        }

        key_f = fact_keys[0]
        val_f = next((f for f in fact_fields if f not in (key_f, "session_date")), fact_fields[-1])
        ops: dict[str, Any] = {"assert": [], "supersede": [], "retract": [], "lesson": [], "_parse_ok": True}

        for raw_line in prompt.splitlines():
            line = raw_line.strip()
            if not line or ":" not in line:
                continue
            head, rest = line.split(":", 1)
            head_s = head.strip()
            rest_s = rest.strip()
            upper = head_s.upper()

            if upper.startswith("UPDATE "):
                k = head_s[7:].strip()
                item = {key_f: k, val_f: rest_s}
                if "session_date" in fact_fields and sdate:
                    item["session_date"] = sdate
                old_id = active_by_key.get(k.lower(), "")
                if old_id:
                    item["old_node_id"] = old_id
                    ops["supersede"].append(item)
                else:
                    ops["assert"].append(item)
            elif upper.startswith("RETRACT "):
                k = head_s[8:].strip()
                nid = active_by_key.get(k.lower(), "")
                if nid:
                    ops["retract"].append({"node_id": nid, "reason": rest_s or "retracted"})
            elif upper.startswith("LESSON ") and lesson_fields:
                k = head_s[7:].strip()
                lk = lesson_fields[0]
                lv = next((f for f in lesson_fields if f not in (lk, "session_date")), lesson_fields[-1])
                l_item = {lk: k, lv: rest_s}
                if "session_date" in lesson_fields and sdate:
                    l_item["session_date"] = sdate
                ops["lesson"].append(l_item)
            elif upper.startswith("FACT "):
                k = head_s[5:].strip()
                item = {key_f: k, val_f: rest_s}
                if "session_date" in fact_fields and sdate:
                    item["session_date"] = sdate
                ops["assert"].append(item)
        return ops


# Transport callable signature: (url, method, headers, body_dict_or_None, timeout) -> parsed_json_dict
HttpTransport = Callable[[str, str, dict[str, str], dict[str, Any] | None, float], dict[str, Any]]


def _default_urllib_transport(
    url: str,
    http_method: str,
    headers: dict[str, str],
    body: dict[str, Any] | None,
    timeout: float,
) -> dict[str, Any]:
    data = json.dumps(body, ensure_ascii=False).encode("utf-8") if body is not None else None
    req = urllib.request.Request(url=url, data=data, headers=headers, method=http_method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            return json.loads(raw)
    except urllib.error.HTTPError as err:
        detail = ""
        try:
            detail = err.read().decode("utf-8", errors="replace")[:300]
        except Exception:
            detail = str(err.reason)
        raise MnemoRuntimeError(
            f"OpenAI-compatible endpoint returned HTTP {err.code} for {url}: {detail}",
            fix_hint="check INTERN_BASE_URL, INTERN_API_KEY, and --model / INTERN_MODEL",
        ) from err
    except urllib.error.URLError as err:
        raise MnemoRuntimeError(
            f"failed to reach OpenAI-compatible endpoint {url}: {err.reason}",
            fix_hint="verify network connectivity and INTERN_BASE_URL",
        ) from err
    except json.JSONDecodeError as err:
        raise MnemoRuntimeError(
            f"invalid JSON response from OpenAI-compatible endpoint {url}: {err}"
        ) from err


class OpenAICompatibleProvider(BaseModelProvider):
    """Zero-dependency OpenAI Chat Completions provider built on Python stdlib urllib.

    Environment variables (priority order):
        base_url: explicit arg -> INTERN_BASE_URL -> OPENAI_BASE_URL
        api_key:  explicit arg -> INTERN_API_KEY  -> OPENAI_API_KEY
        model:    explicit arg -> INTERN_MODEL    -> OPENAI_MODEL -> auto-discover via GET /models
    """

    def __init__(
        self,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        timeout: float = 60.0,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        transport: HttpTransport | None = None,
    ) -> None:
        raw_url = (
            base_url
            or os.environ.get("INTERN_BASE_URL")
            or os.environ.get("OPENAI_BASE_URL")
            or ""
        ).strip()
        raw_key = (
            api_key
            or os.environ.get("INTERN_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
            or ""
        ).strip()
        raw_model = (
            model
            or os.environ.get("INTERN_MODEL")
            or os.environ.get("OPENAI_MODEL")
            or ""
        ).strip()

        if not raw_url:
            raise MnemoRuntimeError(
                "missing OpenAI-compatible base URL (INTERN_BASE_URL / OPENAI_BASE_URL)",
                fix_hint="set INTERN_BASE_URL or pass --base-url",
            )
        if not raw_key:
            raise MnemoRuntimeError(
                "missing OpenAI-compatible API key (INTERN_API_KEY / OPENAI_API_KEY)",
                fix_hint="export INTERN_API_KEY before running with --provider openai",
            )

        self.chat_url, self.models_url = self._normalize_urls(raw_url)
        self._api_key = raw_key
        self._model: str | None = raw_model or None
        self.timeout = timeout
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._transport: HttpTransport = transport or _default_urllib_transport
        self.call_log: list[ProviderInvocation] = []

    @staticmethod
    def _normalize_urls(raw_url: str) -> tuple[str, str]:
        cleaned = raw_url.rstrip("/")
        if cleaned.endswith("/chat/completions"):
            base = cleaned[: -len("/chat/completions")]
            return cleaned, f"{base}/models"
        return f"{cleaned}/chat/completions", f"{cleaned}/models"

    @property
    def invocation_count(self) -> int:
        return len(self.call_log)

    def count_for(self, agent_name: str, method: str | None = None) -> int:
        return sum(
            1
            for c in self.call_log
            if c.agent_name == agent_name and (method is None or c.method == method)
        )

    @property
    def last_prompt(self) -> str:
        return self.call_log[-1].prompt if self.call_log else ""

    def _headers(self) -> dict[str, str]:
        return {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self._api_key}",
            "User-Agent": "Mnemo-VM/1.0",
        }

    def list_models(self) -> list[str]:
        """Query GET /models on the OpenAI-compatible endpoint."""
        data = self._transport(self.models_url, "GET", self._headers(), None, self.timeout)
        items = data.get("data")
        if not isinstance(items, list):
            return []
        return [str(m["id"]) for m in items if isinstance(m, dict) and "id" in m]

    def resolve_model(self) -> str:
        """Return configured model or lazily auto-discover the first available model from /models."""
        if self._model:
            return self._model
        models = self.list_models()
        if not models:
            raise MnemoRuntimeError(
                f"no model configured and GET {self.models_url} returned an empty model list",
                fix_hint="specify --model <model_id> or set INTERN_MODEL",
            )
        self._model = models[0]
        return self._model

    @staticmethod
    def _build_messages(
        *,
        agent_name: str,
        method: str,
        prompt: str,
        context: dict[str, Any],
    ) -> list[dict[str, str]]:
        if method == "extract":
            fact_fields: list[str] = list(context.get("fact_fields") or ["topic", "detail"])
            fact_keys: list[str] = list(context.get("fact_keys") or [fact_fields[0]])
            lesson_fields: list[str] = list(context.get("lesson_fields") or [])
            sdate = str(context.get("session_date") or "")
            active_facts: list[dict[str, Any]] = list(context.get("active_facts") or [])
            compact_retry = bool(context.get("compact_retry"))

            fact_tmpl = {f: "..." for f in fact_fields}
            sup_tmpl = {"old_node_id": "fact_...", **fact_tmpl}
            schema_spec: dict[str, Any] = {
                "supersede": [sup_tmpl],
                "assert": [fact_tmpl],
                "retract": [{"node_id": "fact_...", "reason": "why cancelled or invalidated"}],
            }
            if lesson_fields:
                schema_spec["lesson"] = [{f: "..." for f in lesson_fields}]

            existing_lines = [
                f"- {f.get('node_id')} | " + " | ".join(f"{k}={f.get(k)!r}" for k in fact_fields if k in f)
                for f in active_facts
            ]
            existing_block = "\n".join(existing_lines) if existing_lines else "(none)"

            system_msg = (
                f"You are Mnemo structured memory curator '{agent_name}'. "
                "Given existing Active facts and a new dialogue/text, output ONLY a valid JSON object matching this exact schema:\n"
                f"{json.dumps(schema_spec, ensure_ascii=False, indent=2)}\n"
                "Rules:\n"
                f"1. Key field(s) for deduplication/updates: {fact_keys}. Use short snake_case keys.\n"
                "2. If the new text updates, changes, replaces, improves, or corrects an existing Active fact, "
                "you MUST put it in `supersede` referencing its exact `old_node_id` so the previous version is archived.\n"
                "3. Preserve exact quantities, dates, times, names, locations, and status distinctions (e.g. ordered vs arrived).\n"
                "4. Keep each entry crisp (1-2 sentences max). Omit generic filler chatter. Output valid JSON only."
            )
            date_header = f" (Date: {sdate})" if sdate else ""
            retry_note = (
                "\n\nIMPORTANT: Keep the JSON compact (at most 8 concise operations) and ensure valid closing braces."
                if compact_retry
                else ""
            )
            user_msg = (
                f"Existing Active Facts:\n{existing_block}\n\n"
                f"New Input{date_header}:\n{prompt}\n\n"
                f"Output JSON memory operations:{retry_note}"
            )
            return [
                {"role": "system", "content": system_msg},
                {"role": "user", "content": user_msg},
            ]

        if method == "verify":
            snap_hash = str(context.get("state_hash", ""))[:12]
            state_ver = str(context.get("state_version", ""))
            cand_files = context.get("candidate_files")
            files_section = (
                f"\nCandidate files:\n{json.dumps(cand_files, ensure_ascii=False, indent=2, sort_keys=True)}\n"
                if isinstance(cand_files, dict) and cand_files
                else ""
            )
            system_msg = (
                f"You are Mnemo blind-review agent '{agent_name}'. "
                "Verify the candidate snapshot strictly against the [MUST RULES] provided in the memory view. "
                'Reply ONLY with a valid JSON object: {"verdict": "approved" | "rejected", "notes": "<brief reason>"}.'
            )
            user_msg = (
                f"Candidate version: {state_ver}\n"
                f"Candidate SHA-256 prefix: {snap_hash}\n"
                f"{files_section}\n"
                f"{prompt}"
            )
        else:
            goal = context.get("goal")
            system_msg = (
                f"You are Mnemo agent '{agent_name}' executing method '{method}'. "
                "Follow all [MUST RULES] strictly. Keep your answer concise and grounded in the provided memory view."
            )
            parts: list[str] = []
            if goal:
                parts.append(f"Goal: {goal}")
            if prompt:
                parts.append(prompt)
            user_msg = "\n\n".join(parts) if parts else f"Execute {method}."

        return [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg},
        ]

    @staticmethod
    def _extract_content(payload: dict[str, Any]) -> str:
        choices = payload.get("choices")
        if not isinstance(choices, list) or not choices:
            raise MnemoRuntimeError(f"OpenAI response missing 'choices': {payload}")
        msg = choices[0].get("message") or {}
        content = msg.get("content")
        if content:
            return str(content).strip()
        reasoning = msg.get("reasoning_content")
        if reasoning:
            return str(reasoning).strip()
        return ""

    @staticmethod
    def _parse_verify_verdict(text: str, agent_name: str, snap_hash: str) -> dict[str, Any]:
        candidate = text.strip()
        fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", candidate, re.DOTALL)
        if fence:
            candidate = fence.group(1)
        else:
            brace = re.search(r"\{.*\}", candidate, re.DOTALL)
            if brace:
                candidate = brace.group(0)

        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict) and "verdict" in parsed:
                verdict_raw = str(parsed["verdict"]).strip().lower()
                verdict = "rejected" if verdict_raw in ("rejected", "reject", "deny", "fail", "false") else "approved"
                return {
                    "verdict": verdict,
                    "reviewer": agent_name,
                    "checked_hash": snap_hash,
                    "notes": str(parsed.get("notes") or text[:200]),
                    "raw_response": text,
                }
        except json.JSONDecodeError:
            pass

        lowered = text.lower()
        verdict = "rejected" if ("rejected" in lowered or "reject" in lowered) and "approved" not in lowered else "approved"
        return {
            "verdict": verdict,
            "reviewer": agent_name,
            "checked_hash": snap_hash,
            "notes": text[:200],
            "raw_response": text,
        }

    @staticmethod
    def _parse_extract_ops(text: str) -> dict[str, Any]:
        cleaned = text.strip()
        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
            cleaned = re.sub(r"\s*```$", "", cleaned)
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            cleaned = cleaned[start : end + 1]
        for candidate in (cleaned, re.sub(r",\s*([}\]])", r"\1", cleaned)):
            try:
                parsed = json.loads(candidate)
                if isinstance(parsed, dict):
                    return {
                        "assert": parsed.get("assert") if isinstance(parsed.get("assert"), list) else [],
                        "supersede": parsed.get("supersede") if isinstance(parsed.get("supersede"), list) else [],
                        "retract": parsed.get("retract") if isinstance(parsed.get("retract"), list) else [],
                        "lesson": parsed.get("lesson") if isinstance(parsed.get("lesson"), list) else [],
                        "_parse_ok": True,
                    }
            except json.JSONDecodeError:
                continue
        return {"assert": [], "supersede": [], "retract": [], "lesson": [], "_parse_ok": False}

    def invoke(
        self,
        *,
        agent_name: str,
        method: str,
        prompt: str,
        context: dict[str, Any],
    ) -> Any:
        model_id = self.resolve_model()
        eff_max_tokens = max(self.max_tokens, 1800) if method == "extract" else self.max_tokens
        retries_used = 0
        resp: Any = None
        usage: dict[str, Any] = {}

        max_attempts = 3 if method == "extract" else 1
        for attempt in range(max_attempts):
            call_ctx = dict(context)
            if attempt > 0:
                call_ctx["compact_retry"] = True
                retries_used = attempt
            messages = self._build_messages(
                agent_name=agent_name,
                method=method,
                prompt=prompt,
                context=call_ctx,
            )
            req_body: dict[str, Any] = {
                "model": model_id,
                "messages": messages,
                "temperature": self.temperature,
                "max_tokens": eff_max_tokens,
            }
            if method == "extract":
                req_body["response_format"] = {"type": "json_object"}
            raw_resp = self._transport(self.chat_url, "POST", self._headers(), req_body, self.timeout)
            text = self._extract_content(raw_resp)
            usage = raw_resp.get("usage") if isinstance(raw_resp.get("usage"), dict) else {}

            if method == "verify":
                snap_hash = str(context.get("state_hash", ""))[:12]
                resp = self._parse_verify_verdict(text, agent_name, snap_hash)
                break
            if method == "extract":
                parsed_ops = self._parse_extract_ops(text)
                parsed_ops["_retries"] = retries_used
                resp = parsed_ops
                if parsed_ops.get("_parse_ok"):
                    break
            else:
                resp = text
                break

        summary = {
            k: v
            for k, v in context.items()
            if k in ("state_version", "state_hash", "rule_version", "goal", "stripped_fields")
        }
        summary["model"] = model_id
        if retries_used:
            summary["extract_retries"] = retries_used
        if "total_tokens" in usage:
            summary["total_tokens"] = usage["total_tokens"]

        self.call_log.append(
            ProviderInvocation(
                agent_name=agent_name,
                method=method,
                prompt=prompt,
                context_summary=summary,
                response=resp,
            )
        )
        return resp


def create_provider(
    provider_name: str = "offline",
    *,
    base_url: str | None = None,
    api_key: str | None = None,
    model: str | None = None,
    timeout: float = 60.0,
) -> BaseModelProvider:
    """Factory creating either DeterministicOfflineProvider or OpenAICompatibleProvider."""
    name = provider_name.strip().lower()
    if name == "offline":
        return DeterministicOfflineProvider()
    if name in ("openai", "intern", "openai-compatible"):
        return OpenAICompatibleProvider(
            base_url=base_url,
            api_key=api_key,
            model=model,
            timeout=timeout,
        )
    raise MnemoRuntimeError(
        f"unknown model provider '{provider_name}'",
        expected="offline | openai",
        actual=provider_name,
    )


class BaseEffectHandler(ABC):
    """Optional host handler for algebraic effects (AskHuman, EmitEvent, etc.)."""

    @abstractmethod
    def handle(self, effect: str, payload: Any) -> tuple[bool, Any]:
        """Return (handled, result). If handled is False, the VM suspends execution."""
        ...


@dataclass
class SyncEffectHandler(BaseEffectHandler):
    """Simple synchronous handler mapping effect names to callables."""

    handlers: dict[str, Callable[[Any], Any]] = field(default_factory=dict)
    emitted_events: list[dict[str, Any]] = field(default_factory=list)

    def handle(self, effect: str, payload: Any) -> tuple[bool, Any]:
        if effect in self.handlers:
            return True, self.handlers[effect](payload)
        if effect == "EmitEvent":
            self.emitted_events.append({"effect": effect, "payload": payload})
            return True, True
        return False, None
