"""Sign in with ChatGPT for a public, dynamically registered Corvus client."""

import math
import secrets
import time
from datetime import datetime, timezone
from urllib.parse import urlencode, urlsplit
from uuid import uuid4

import httpx

from ..providers.base import ProviderError
from . import browser, credentials

ISSUER = "https://auth.openai.com"
TOKEN = ISSUER + "/api/accounts/oauth/token"
RESOURCE = "https://api.openai.com/v1"
USAGE = "https://chatgpt.com/settings/usage"
DYNAMIC = "dynamic_agent_client"
DIRECT = "chatgpt.tokens.use.direct"
SCOPES = f"openid profile email offline_access resource.invoke {DIRECT}"
LOGIN = "Run corvus login openai."
REVOKED = {"invalid_refresh_token", "refresh_token_expired", "refresh_token_invalidated",
           "refresh_token_reused"}
TERMINAL_REFRESH_ERRORS = REVOKED | {"invalid_grant", "token_expired"}


class TemporaryError(ProviderError):
    """Temporary service failure. Keep the current registration and tokens."""


def _request(url: str, form: dict | None = None) -> httpx.Response:
    try:
        response = httpx.request("GET" if form is None else "POST", url, data=form,
                                 timeout=15, trust_env=False, follow_redirects=False)
    except httpx.HTTPError:
        raise TemporaryError("ChatGPT authentication connection failed. Try again later.") from None
    if response.status_code >= 500 or response.status_code in (408, 429):
        raise TemporaryError("ChatGPT authentication temporarily unavailable. Try again later.")
    return response


def _json(response: httpx.Response) -> dict:
    try:
        data = response.json()
    except ValueError:
        data = None
    if not isinstance(data, dict):
        raise ProviderError("Invalid ChatGPT authentication response.")
    return data


def _error(data: dict) -> str:
    error = data.get("error")
    code = error.get("code") if isinstance(error, dict) else error
    return code if isinstance(code, str) else ""


def _identity(token: str, client_id: str, nonce: str, *, refresh: bool = False) -> dict:
    import jwt

    keys = _json(_request(ISSUER + "/.well-known/jwks.json"))
    try:
        header = jwt.get_unverified_header(token)
        kid = header.get("kid")
        if header.get("alg") != "RS256" or not isinstance(kid, str) or not kid:
            raise ValueError
        key, = [k for k in jwt.PyJWKSet.from_dict(keys).keys if k.key_id == kid]
        if key.algorithm_name != "RS256" or key.public_key_use not in (None, "sig"):
            raise ValueError
        claims = jwt.decode(token, key, algorithms=["RS256"], audience=client_id,
                            issuer=ISSUER, options={"require": ["sub", "exp", "iat", "iss", "aud"]})
        if not isinstance(claims["sub"], str) or not claims["sub"].strip():
            raise ValueError
        if "sid" in claims and (not isinstance(claims["sid"], str) or not claims["sid"].strip()):
            raise ValueError
        if claims.get("azp", client_id) != client_id:
            raise ValueError
        if not refresh or "nonce" in claims:
            if not nonce or not secrets.compare_digest(claims["nonce"], nonce):
                raise ValueError
        return claims
    except (jwt.PyJWTError, TypeError, ValueError, KeyError, AttributeError, OverflowError):
        raise ProviderError("ChatGPT identity verification failed. " + LOGIN) from None


def _timestamp(value: object) -> float:
    try:
        if isinstance(value, str) and not value.isdigit():
            stamp = datetime.fromisoformat(value)
            if stamp.tzinfo is None:
                raise ValueError
            return stamp.timestamp()
        if isinstance(value, bool):
            raise ValueError
        result = float(value)
        if math.isfinite(result) and 0 <= result < 253402300800:
            return result
    except (ValueError, TypeError, OverflowError):
        pass
    raise ProviderError("Invalid ChatGPT token timing information.")


def _session(data: dict, now: float, client_id: str, nonce: str, previous: dict) -> dict:
    old = previous.get("session", {})
    refresh = bool(old)
    scope = data.get("scope", old.get("scope", ""))
    if not isinstance(scope, str):
        raise ProviderError("Invalid ChatGPT authorization scopes.")
    access = data.get("access_token")
    if (not isinstance(access, str) or not access or not access.isascii()
            or not access.isprintable() or " " in access
            or str(data.get("token_type")).lower() != "bearer"):
        raise ProviderError("Invalid ChatGPT bearer credential.")
    renewal = data.get("refresh_token")
    if renewal is not None and (not isinstance(renewal, str) or not renewal):
        raise ProviderError("Invalid ChatGPT renewal credential. " + LOGIN)
    if (refresh or "offline_access" in scope.split()) and not renewal:
        raise ProviderError("Missing ChatGPT renewal credential. " + LOGIN)
    identity = data.get("id_token", old.get("id_token"))
    if not isinstance(identity, str) or not identity:
        raise ProviderError("Missing ChatGPT identity token. " + LOGIN)
    if not refresh or "id_token" in data:
        claims = _identity(identity, client_id, nonce, refresh=refresh)
        if previous.get("subject", claims["sub"]) != claims["sub"]:
            raise ProviderError("ChatGPT account does not match this registration.")
        previous["subject"] = claims["sub"]
        email = claims.get("email")
        if isinstance(email, str) and email.isprintable():
            previous["email"] = email
    lifetime = _timestamp(data.get("expires_in"))
    if not 0 < lifetime <= 86400:
        raise ProviderError("Invalid ChatGPT access token lifetime.")
    return dict(access_token=access, refresh_token=renewal, id_token=identity, scope=scope,
                nonce=nonce, expires_at=now + lifetime, refresh_expires_at=now + 30 * 86400,
                earliest_refresh_at=_timestamp(data.get("earliest_refresh_at", 0)),
                login_id=old.get("login_id", uuid4().hex))


def _authorize(record: dict, client_id: str) -> tuple[str, str, str, str, str]:
    from oauthlib.oauth2 import WebApplicationClient

    state, nonce, verifier = (secrets.token_urlsafe(48) for _ in range(3))
    challenge = WebApplicationClient(client_id).create_code_challenge(verifier, "S256")

    def build_url(redirect: str) -> str:
        params = dict(client_id=client_id, ext_agent_host_id=record["ext_agent_host_id"],
                      response_type="code", redirect_uri=redirect, scope=SCOPES, resource=RESOURCE,
                      state=state, nonce=nonce, code_challenge_method="S256", code_challenge=challenge)
        if client_id == DYNAMIC:
            params["agent_name_hint"] = "Corvus"
        elif session := record.get("session"):
            params["id_token_hint"] = session["id_token"]
            if DIRECT not in session["scope"].split():
                params["prompt"] = "consent"
        return ISSUER + "/api/accounts/authorize?" + urlencode(params)

    redirect, result = browser.receive(build_url)
    if not secrets.compare_digest(result.get("state", "").encode(), state.encode()):
        raise ProviderError("Invalid ChatGPT callback state. " + LOGIN)
    if "error" in result:
        raise ProviderError("ChatGPT authorization declined or cancelled. " + LOGIN)
    issued = result.get("client_id", client_id)
    if (not issued or issued == DYNAMIC or not issued.isascii() or not issued.isprintable()
            or (client_id != DYNAMIC and issued != client_id) or not result.get("code")):
        raise ProviderError("Invalid ChatGPT registration callback. " + LOGIN)
    return issued, nonce, redirect, verifier, result["code"]


def login() -> str:
    with credentials.locked() as record:
        if not record:
            record["ext_agent_host_id"] = uuid4().urn
            credentials.save(record)
        original = record.copy()
    client_id = record.get("client_id", DYNAMIC)
    for attempt in range(2):
        client_id, nonce, redirect, verifier, code = _authorize(record, client_id)
        response = _request(TOKEN, dict(grant_type="authorization_code", client_id=client_id,
                                        code=code, code_verifier=verifier, redirect_uri=redirect,
                                        resource=RESOURCE))
        now = time.time()
        data = _json(response)
        if response.status_code == 200:
            break
        if attempt or _error(data) != "invalid_grant":
            raise ProviderError("ChatGPT authorization exchange failed. " + LOGIN)

    record.pop("session", None)
    record["issuer"] = ISSUER
    record["client_id"] = client_id
    record["session"] = _session(data, now, client_id, nonce, record)
    permitted = DIRECT in record["session"]["scope"].split()
    welcome = permitted and not record.get("welcomed")
    if welcome:
        record["welcomed"] = True
    with credentials.locked() as current:
        if current != original:
            raise ProviderError("ChatGPT session changed during login. " + LOGIN)
        credentials.save(record)
    if not permitted:
        return "Signed in. ChatGPT plan usage was not granted. To request permission, " + LOGIN
    if welcome:
        return f"Signed in. Eligible Corvus requests use your ChatGPT plan or credits. Manage usage: {USAGE}"
    return "Signed in with ChatGPT."


def _clear(record: dict) -> None:
    record.pop("session", None)
    credentials.save(record)


def access_token(expected: tuple | None = None) -> str:
    with credentials.locked() as record:
        session = record.get("session")
        if not session:
            raise ProviderError("ChatGPT is signed out. " + LOGIN)
        if expected is not None and expected != _scope(record):
            raise ProviderError("ChatGPT account changed. Review the destination and try again.")
        if DIRECT not in session["scope"].split():
            raise ProviderError("ChatGPT plan permission missing. " + LOGIN)
        now = time.time()
        if now >= session["expires_at"] - 60:
            if not session["refresh_token"] or now >= session["refresh_expires_at"]:
                if now < session["expires_at"]:
                    return session["access_token"]
                _clear(record)
                raise ProviderError("ChatGPT session expired. " + LOGIN)
            if now < session["earliest_refresh_at"]:
                if now < session["expires_at"]:
                    return session["access_token"]
                raise TemporaryError("ChatGPT renewal is not yet allowed. Try again later.")
            response = _request(TOKEN, dict(grant_type="refresh_token", resource=RESOURCE,
                                            client_id=record["client_id"],
                                            refresh_token=session["refresh_token"]))
            data = _json(response)
            if response.status_code != 200:
                if _error(data) in TERMINAL_REFRESH_ERRORS:
                    _clear(record)
                    raise ProviderError("ChatGPT session revoked or expired. " + LOGIN)
                if _error(data) == "invalid_client":
                    raise ProviderError("ChatGPT rejected the saved client registration.")
                raise ProviderError("ChatGPT renewal failed. Check corvus auth status.")
            session = _session(data, time.time(), record["client_id"], session["nonce"], record)
            record["session"] = session
            credentials.save(record)
            if DIRECT not in session["scope"].split():
                raise ProviderError("ChatGPT plan permission missing. " + LOGIN)
        return session["access_token"]


def invalidate(access: str) -> None:
    """A late failure must never sign out a newer session."""
    with credentials.locked() as record:
        session = record.get("session")
        if session and secrets.compare_digest(session["access_token"], access):
            _clear(record)


def _scope(record: dict) -> tuple:
    return (record.get("client_id"), record.get("subject"), record.get("session", {}).get("login_id"))


def destination() -> tuple[str, tuple]:
    with credentials.locked() as record:
        if not record.get("session"):
            return "ChatGPT plan · signed out. " + LOGIN, _scope(record)
        if DIRECT not in record["session"]["scope"].split():
            return "ChatGPT plan permission missing. " + LOGIN, _scope(record)
        account = record.get("email", "signed in")
        return f"Using ChatGPT plan ({account}) · Manage usage: {USAGE}", _scope(record)


def status() -> str:
    with credentials.locked() as record:
        session = record.get("session")
        if not session:
            return "ChatGPT: signed out"
        expires = session["refresh_expires_at"] if session["refresh_token"] else session["expires_at"]
        if time.time() >= expires:
            lines = ["ChatGPT: expired. " + LOGIN]
        else:
            lines = ["ChatGPT: signed in (local record)"]
        if record.get("email"):
            lines.append(f"Account: {record['email']}")
        granted = DIRECT in session["scope"].split()
        lines.append("Plan permission: " + ("granted" if granted else "missing"))
        for label, field in (("Access expires", "expires_at"), ("Renewal expires", "refresh_expires_at")):
            if field == "refresh_expires_at" and not session["refresh_token"]:
                continue
            stamp = datetime.fromtimestamp(session[field], timezone.utc)
            lines.append(f"{label}: {stamp.isoformat(timespec='seconds')}")
        lines.append(f"Manage usage: {USAGE}")
        return "\n".join(lines)


def _revoke(client_id: str, token: str) -> bool:
    for attempt in range(2):
        try:
            discovery = _json(_request(ISSUER + "/.well-known/openid-configuration"))
            endpoint = discovery.get("revocation_endpoint")
            if (discovery.get("issuer") != ISSUER or not isinstance(endpoint, str)
                    or urlsplit(endpoint).scheme != "https" or urlsplit(endpoint).netloc != "auth.openai.com"):
                return False
            response = _request(endpoint, dict(client_id=client_id, token=token,
                                               token_type_hint="refresh_token"))
            return response.status_code == 200
        except TemporaryError:
            if not attempt:
                time.sleep(1)
        except (ProviderError, ValueError):
            return False
    return False


def logout() -> str:
    with credentials.locked() as record:
        session = record.get("session")
        if not session:
            return "ChatGPT is already signed out."
        try:
            token = session["refresh_token"]
            confirmed = not token or _revoke(record["client_id"], token)
        finally:
            _clear(record)
    if not confirmed:
        return "Signed out locally. Remote revocation unconfirmed. Disconnect Corvus in ChatGPT Settings."
    return "Signed out of ChatGPT."
