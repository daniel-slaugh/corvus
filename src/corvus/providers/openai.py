"""Stateless Responses API adapter. Corvus supplies the entire conversation."""

import os
import re
from collections.abc import Generator, Iterator, Sequence
from contextlib import contextmanager
from typing import TYPE_CHECKING

import httpx

from ..auth import openai as oauth
from .base import Location, Message, ProviderError

if TYPE_CHECKING:
    from openai import OpenAI

API_URL = oauth.RESOURCE
DEFAULT_KEY_ENV = "OPENAI_API_KEY"


def _failure(code: str | None, status: int | None = None, *, plan: bool = False) -> ProviderError:
    if plan:
        if code in oauth.REVOKED:
            return ProviderError("ChatGPT credentials expired or revoked. " + oauth.LOGIN)
        if code == "subscription_sharing_usage_limit_exceeded":
            return ProviderError(f"ChatGPT plan or app usage limit reached. Manage usage: {oauth.USAGE}")
        if code == "subscription_sharing_user_not_eligible":
            return ProviderError("ChatGPT plan use is unavailable for this account or workspace.")
        if code == "subscription_sharing_unsupported_capability":
            return ProviderError("ChatGPT plan does not support this model or request feature.")
        if code == "subscription_sharing_route_not_supported":
            return ProviderError("ChatGPT plan does not support this API route.")
        if status == 503 or code in ("subscription_sharing_usage_unavailable",
                                     "subscription_sharing_user_unavailable"):
            return ProviderError("ChatGPT plan access temporarily unavailable. Try again later.")
        if status in (401, 403) or code in ("invalid_api_key", "subscription_sharing_invalid_user",
                                           "chatpass_v2_scope_not_authorized",
                                           "chatpass_v2_invalid_authorization_context"):
            return ProviderError("Check ChatGPT account, policy and permissions. " + oauth.LOGIN)
        if status == 429 or code == "insufficient_quota":
            return ProviderError(f"ChatGPT usage limited. Manage usage: {oauth.USAGE}")
    # Never forward SDK messages, response bodies or headers to the terminal.
    if code == "context_length_exceeded":
        detail = "Context limit exceeded. Start a shorter chat or use a larger-context model."
    elif code == "insufficient_quota":
        detail = "Insufficient quota. Check API billing and project limits."
    elif status == 401 or code == "invalid_api_key":
        detail = "Invalid API credentials. Check the configured API key."
    elif status == 403:
        detail = "Permission denied. Check project and model access."
    elif status == 404 or code == "model_not_found":
        detail = "Model unavailable. Check the model ID and project access."
    elif status == 429 or code in ("rate_limit_exceeded", "rate_limit"):
        detail = "Rate limited. Wait before trying again."
    elif (status and status >= 500) or code == "server_error":
        detail = "Server error. Try again later."
    elif status in (400, 422):
        detail = "Request rejected. Check model compatibility with text input and Responses."
    else:
        detail = "Request failed. Check the model, permissions and service availability."
    return ProviderError(f"OpenAI: {detail}")


class OpenAIProvider:
    name = "openai"

    def __init__(self, api_key_env: str = DEFAULT_KEY_ENV, auth: str = "api_key"):
        if auth not in ("api_key", "oauth"):
            raise ValueError("Invalid OpenAI auth method")
        self.api_key_env = api_key_env
        self.plan = auth == "oauth"
        self._expected = None
        self.display_names: dict[str, str] = {}

    def transmission_info(self) -> tuple[str, tuple]:
        if self.plan:
            label, self._expected = oauth.destination()
            return label, ("oauth", *self._expected)
        return "Paid API key billing", ("api_key", self.api_key_env)

    def location(self, model: str, *, refresh: bool = True) -> Location:
        return "remote"

    @contextmanager
    def _client(self) -> Iterator["OpenAI"]:
        if self.plan:
            key = oauth.access_token(self._expected)
        else:
            key = os.environ.get(self.api_key_env, "").strip()
        if not key:
            raise ProviderError(f"OpenAI: set {self.api_key_env} to an API key.")
        if not key.isascii() or not key.isprintable() or " " in key:
            raise ProviderError("OpenAI: invalid API key format.")
        if os.getenv("OPENAI_CUSTOM_HEADERS"):
            raise ProviderError("OpenAI: unset OPENAI_CUSTOM_HEADERS to use Corvus.")

        import openai

        try:
            # Pin the origin and avoid ambient proxies, redirects and duplicate paid requests.
            with httpx.Client(trust_env=False, follow_redirects=False) as http:
                with openai.OpenAI(
                    api_key=key, base_url=API_URL, http_client=http,
                    timeout=httpx.Timeout(120, connect=10), max_retries=0,
                ) as client:
                    yield client
        except (openai.APITimeoutError, httpx.TimeoutException):
            raise ProviderError("OpenAI: request timed out. Check connectivity.") from None
        except (openai.APIConnectionError, httpx.HTTPError):
            raise ProviderError("OpenAI: connection failed. Check network access.") from None
        except openai.APIError as error:
            code = error.code if isinstance(error.code, str) else None
            status = getattr(error, "status_code", None)
            if self.plan and code in oauth.REVOKED:
                oauth.invalidate(key)
            failure = _failure(code, status, plan=self.plan)
            if self.plan and status:
                detail = f"HTTP {status}"
                request_id = getattr(error, "request_id", None)
                if request_id and re.fullmatch(r"req_[a-zA-Z0-9_-]{1,96}", request_id):
                    detail += f", request {request_id}"
                failure = ProviderError(f"{failure} ({detail})")
            raise failure from None
        except (openai.OpenAIError, ValueError, TypeError, AttributeError, KeyError, RuntimeError):
            raise ProviderError("OpenAI: invalid response or client configuration.") from None

    def list_models(self) -> list[str]:
        with self._client() as client:
            if self.plan:
                # The plan catalog has a different schema from the API-key list.
                catalog = client.get("/models", cast_to=dict)
                self.display_names.clear()
                for item in catalog["models"]:
                    if item.get("visibility") == "list":
                        slug = item["slug"]
                        display = item.get("display_name", slug)
                        if not isinstance(display, str) or not display.isprintable():
                            raise ProviderError("OpenAI: malformed model display name.")
                        self.display_names[slug] = display
                names = list(self.display_names)
            else:
                names = [model.id for model in client.models.list()]
            if not all(isinstance(name, str) and name.isprintable() and name for name in names):
                raise ProviderError("OpenAI: malformed model listing.")
            return names

    def chat(
        self, messages: Sequence[Message], model: str
    ) -> Generator[str, None, None]:
        with self._client() as client:
            with client.responses.create(
                model=model,
                input=[
                    {"role": "developer" if self.plan and m["role"] == "system" else m["role"],
                     "content": m["content"]}
                    for m in messages
                ],
                stream=True,
                store=False,
            ) as stream:
                refusal_started = False
                for event in stream:
                    if event.type in ("response.output_text.delta", "response.refusal.delta"):
                        if not isinstance(event.delta, str):
                            raise ProviderError("OpenAI: malformed text delta.")
                        if event.delta:
                            if event.type == "response.refusal.delta":
                                refusal_started = True
                            yield event.delta
                    elif event.type == "response.refusal.done":
                        if not refusal_started and isinstance(event.refusal, str):
                            yield event.refusal
                        refusal_started = False
                    elif event.type == "response.completed":
                        if event.response.status != "completed":
                            raise ProviderError("OpenAI: inconsistent completion event.")
                        return
                    elif event.type == "response.failed":
                        error = event.response.error
                        raise _failure(error.code if error else None, plan=self.plan)
                    elif event.type == "response.incomplete":
                        details = event.response.incomplete_details
                        reason = getattr(details, "reason", None)
                        if reason == "max_output_tokens":
                            raise ProviderError("OpenAI: incomplete response, output limit reached.")
                        raise ProviderError("OpenAI: incomplete response.")
                    elif event.type == "error":
                        raise _failure(event.code, plan=self.plan)
                raise ProviderError("OpenAI: stream ended before successful completion.")
