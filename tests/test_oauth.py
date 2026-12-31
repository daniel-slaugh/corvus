import io
import json
import os
import socket
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from urllib.parse import parse_qsl, urlsplit

import httpx
import jwt
from cryptography.hazmat.primitives.asymmetric import rsa
from oauthlib.oauth2 import WebApplicationClient

from corvus import config, storage
from corvus.__main__ import run
from corvus.auth import browser, credentials, openai as auth
from corvus.providers.base import ProviderError
from corvus.providers.openai import OpenAIProvider
from tests.test_openai import COMPLETE, Events, delta


class OAuthTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        cls.other = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        cls.jwk = jwt.algorithms.RSAAlgorithm.to_jwk(cls.key.public_key(), as_dict=True)
        cls.jwk.update(kid="current", alg="RS256", use="sig")

    def setUp(self):
        home = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(Path, "home", return_value=home))
        self.enterContext(patch.dict(os.environ, {
            "HOME": str(home), "CORVUS_CONFIG": "", "OPENAI_API_KEY": "never-use-this-key", "OPENAI_CUSTOM_HEADERS": "",
        }))
        self.config = home / ".config/corvus/config.toml"
        self.config.parent.mkdir(parents=True)
        self.config.write_text('[providers.openai]\nenabled=true\nauth="oauth"')
        self.path = credentials.directory() / "openai.json"
        self.errors = self.enterContext(redirect_stderr(io.StringIO()))
        self.http = self.enterContext(patch.object(httpx.HTTPTransport, "handle_request"))
        self.http.side_effect = self.handle
        self.browser = self.enterContext(patch.object(browser, "receive", side_effect=self.receive))
        self.requests = []
        self.forms = []
        self.claims = {}
        self.signer = self.key
        self.scope = auth.SCOPES
        self.callback = {}
        self.refresh = None
        self.revoke = 200
        self.events = (delta("answer"), COMPLETE)

    def receive(self, build_url):
        redirect = "http://127.0.0.1:4567/auth/callback"
        url = urlsplit(build_url(redirect))
        self.assertEqual(url.geturl().split("?")[0], auth.ISSUER + "/api/accounts/authorize")
        params = dict(parse_qsl(url.query))
        self.requests.append(params)
        result = {"state": params["state"], "code": "private-code"}
        if params["client_id"] == auth.DYNAMIC:
            result["client_id"] = "issued"
        result.update(self.callback)
        return redirect, result

    def handle(self, request):
        url = str(request.url)
        if url == auth.ISSUER + "/.well-known/jwks.json":
            return httpx.Response(200, json={"keys": [self.jwk]})
        if url == auth.ISSUER + "/.well-known/openid-configuration":
            return httpx.Response(200, json={
                "issuer": auth.ISSUER, "revocation_endpoint": auth.ISSUER + "/revoke",
            })
        if url == auth.ISSUER + "/revoke":
            self.assertEqual(dict(parse_qsl(request.content.decode())), {
                "client_id": "issued", "token": "private-refresh", "token_type_hint": "refresh_token",
            })
            return httpx.Response(self.revoke)
        if url == auth.TOKEN:
            form = dict(parse_qsl(request.content.decode()))
            self.forms.append(form)
            self.assertEqual(form["client_id"], "issued")
            self.assertEqual(form["resource"], auth.RESOURCE)
            self.assertNotIn("client_secret", form)
            data = dict(scope=self.scope, token_type="Bearer", expires_in=3600,
                        access_token="private-access", refresh_token="private-refresh",
                        earliest_refresh_at=int(time.time()) - 1)
            if form["grant_type"] == "refresh_token":
                self.assertNotIn("scope", form)
                if self.refresh is not None:
                    return self.refresh
                data.update(access_token="renewed", refresh_token="rotated")
            else:
                params = self.requests[-1]
                self.assertEqual(form["redirect_uri"], params["redirect_uri"])
                self.assertEqual(form["code"], "private-code")
                self.assertEqual(WebApplicationClient("issued").create_code_challenge(
                    form["code_verifier"], "S256"), params["code_challenge"])
                claims = dict(sub="verified", iss=auth.ISSUER, aud="issued", nonce=params["nonce"],
                              iat=int(time.time()), exp=int(time.time()) + 3600, email="me@example.org")
                claims.update(self.claims)
                data["id_token"] = jwt.encode(claims, self.signer, algorithm="RS256",
                                              headers={"kid": "current"})
            return httpx.Response(200, json=data)
        self.assertIn(request.headers["Authorization"], ("Bearer private-access", "Bearer renewed"))
        if url == auth.RESOURCE + "/models":
            self.assertEqual(request.content, b"")
            return httpx.Response(200, json={"models": [
                {"slug": "b", "display_name": "Model B", "visibility": "list"},
                {"slug": "hidden", "visibility": "hide"},
                {"slug": "a", "display_name": "Model A", "visibility": "list"},
            ]})
        self.assertEqual(url, auth.RESOURCE + "/responses")
        self.stream = Events(*self.events)
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=self.stream)

    def cli(self, *args, prompts=()):
        output = io.StringIO()
        with redirect_stdout(output), patch("sys.argv", ["corvus", *args]):
            with patch("sys.stdin.isatty", return_value=True):
                with patch("builtins.input", side_effect=[*prompts, "/exit"]):
                    run()
        return output.getvalue()

    def expire(self, **changes):
        with credentials.locked() as record:
            record["session"]["expires_at"] = time.time() - 1
            record["session"].update(changes)
            credentials.save(record)

    def test_registration_returning_and_local_status(self):
        self.assertIn("Eligible", self.cli("login", "openai"))
        first, = self.requests
        self.assertEqual(first["client_id"], "dynamic_agent_client")
        self.assertEqual(first["agent_name_hint"], "Corvus")
        self.assertTrue(first["ext_agent_host_id"].startswith("urn:uuid:"))
        self.assertEqual(first["scope"], auth.SCOPES)
        self.assertEqual(first["resource"], auth.RESOURCE)
        self.assertEqual(first["code_challenge_method"], "S256")
        self.assertEqual(self.path.stat().st_mode & 0o777, 0o600)
        self.assertEqual(self.path.parent.stat().st_mode & 0o777, 0o700)
        self.http.reset_mock()
        status = self.cli("auth", "status")
        self.http.assert_not_called()
        self.assertIn("me@example.org", status)
        self.assertIn("Access expires", status)
        self.assertNotIn("Eligible", self.cli("login", "openai"))
        second = self.requests[-1]
        self.assertNotIn("agent_name_hint", second)
        self.assertEqual(second["client_id"], "issued")
        self.assertEqual(first["ext_agent_host_id"], second["ext_agent_host_id"])
        self.assertNotIn("prompt", second)
        for field in ("state", "nonce", "code_challenge"):
            self.assertNotEqual(first[field], second[field])
        for secret in ("private-access", "private-refresh", "private-code", second["id_token_hint"]):
            self.assertNotIn(secret, status + self.errors.getvalue())

    def test_denied_or_invalid_callback(self):
        for callback in ({"state": "wrong"}, {"error": "access_denied"},
                         {"client_id": ""}, {"code": ""}, {"client_id": auth.DYNAMIC}):
            self.callback = callback
            with self.subTest(callback=callback), self.assertRaises(ProviderError):
                auth.login()
        self.http.assert_not_called()

    def test_verify_identity_before_replacement(self):
        auth.login()
        original = self.path.read_bytes()
        for claims in ({"nonce": "wrong"}, {"iss": "https://invalid.example"},
                       {"aud": "other"}, {"exp": 1}, {"sub": "different"}):
            self.claims = claims
            with self.subTest(claims=claims), self.assertRaises(ProviderError):
                auth.login()
        self.claims = {}
        self.signer = self.other
        with self.assertRaisesRegex(ProviderError, "verification"):
            auth.login()
        self.callback = {"client_id": "another"}
        with self.assertRaisesRegex(ProviderError, "callback"):
            auth.login()
        self.assertEqual(self.path.read_bytes(), original)

    def test_identity_only_then_consent(self):
        self.scope = "openid email"
        self.assertIn("not granted", auth.login())
        self.http.reset_mock()
        with self.assertRaisesRegex(ProviderError, "permission"):
            OpenAIProvider(auth="oauth").list_models()
        self.http.assert_not_called()
        self.scope = auth.SCOPES
        self.assertIn("Eligible", auth.login())
        self.assertEqual(self.requests[-1]["prompt"], "consent")

    def test_serial_refresh_and_rotation(self):
        auth.login()
        self.expire()
        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(lambda _: auth.access_token(), range(4)))
        self.assertEqual(results, ["renewed"] * 4)
        self.assertEqual(len(self.forms), 2)
        self.assertEqual(self.forms[-1]["refresh_token"], "private-refresh")
        self.expire()
        auth.access_token()
        self.assertEqual(self.forms[-1]["refresh_token"], "rotated")

    def test_earliest_refresh_and_expiration(self):
        auth.login()
        self.expire(expires_at=time.time() + 20, earliest_refresh_at=time.time() + 10)
        self.assertEqual(auth.access_token(), "private-access")
        self.expire()
        with self.assertRaises(auth.TemporaryError):
            auth.access_token()
        self.expire(refresh_expires_at=1)
        with self.assertRaisesRegex(ProviderError, "login openai"):
            auth.access_token()
        self.assertEqual(len(self.forms), 1)
        self.assertNotIn("private-refresh", self.path.read_text())

    def test_transient_and_revoked_refresh(self):
        auth.login()
        self.expire()
        original = self.path.read_bytes()
        self.refresh = httpx.Response(503)
        with self.assertRaises(auth.TemporaryError):
            auth.access_token()
        self.assertEqual(self.path.read_bytes(), original)
        self.refresh = httpx.Response(400, json={"error": "invalid_grant", "detail": "private-refresh"})
        with self.assertRaisesRegex(ProviderError, "login openai") as error:
            auth.access_token()
        self.assertNotIn("private-refresh", str(error.exception))
        self.assertNotIn("session", json.loads(self.path.read_text()))
        auth.login()
        self.assertEqual(self.requests[-1]["client_id"], "issued")
        self.assertNotIn("id_token_hint", self.requests[-1])

    def test_logout_and_unconfirmed_revocation(self):
        auth.login()
        self.assertIn("Signed out", self.cli("logout", "openai"))
        self.assertNotIn("session", json.loads(self.path.read_text()))
        auth.login()
        self.assertNotIn("id_token_hint", self.requests[-1])
        self.revoke = 503
        with patch.object(time, "sleep") as sleep:
            self.assertIn("unconfirmed", auth.logout())
            sleep.assert_called_once()
        self.assertIn("signed out", auth.status())

    def test_no_billing_fallback(self):
        with self.assertRaisesRegex(ProviderError, "login openai"):
            OpenAIProvider(auth="oauth").list_models()
        self.browser.assert_not_called()
        self.http.assert_not_called()
        auth.login()
        del os.environ["OPENAI_API_KEY"]
        self.http.reset_mock()
        with self.assertRaisesRegex(ProviderError, "OPENAI_API_KEY"):
            OpenAIProvider().list_models()
        self.http.assert_not_called()
        with self.assertRaises(ValueError):
            config.validate({"providers": {"openai": {"auth": "wrong"}}})

    def test_catalog_and_payload(self):
        del os.environ["OPENAI_API_KEY"]
        auth.login()
        models = self.cli("models", "--provider", "openai")
        self.assertLess(models.index("b (Model B)"), models.index("a (Model A)"))
        self.assertNotIn("hidden", models)
        messages = [{"role": role, "content": text} for role, text in [
            ("system", "rules"), ("user", "reference"), ("user", "first"),
            ("assistant", "answer"), ("user", "next"),
        ]]
        self.assertEqual(list(OpenAIProvider(auth="oauth").chat(messages, "b")), ["answer"])
        request, = self.http.call_args.args
        self.assertEqual(json.loads(request.content), {
            "model": "b", "stream": True, "store": False,
            "input": [{"role": "developer", "content": "rules"}, *messages[1:]],
        })

    def test_usage_limit_and_interruption(self):
        auth.login()
        self.events = (delta("partial"), {"type": "response.failed", "response": {
            "error": {"code": "subscription_sharing_usage_limit_exceeded", "message": "private-access"}}})
        with self.assertRaisesRegex(ProviderError, auth.USAGE) as error:
            list(OpenAIProvider(auth="oauth").chat([], "b"))
        self.assertNotIn("private-access", str(error.exception))
        self.assertTrue(self.stream.closed)
        self.events = (delta("partial"), KeyboardInterrupt())
        status = self.cli("chat", "--model", "openai/b", prompts=["/status", "hello", "yes"])
        self.assertIn("Using ChatGPT plan", status)
        self.assertIn(auth.USAGE, self.errors.getvalue())
        with storage.connect() as db:
            self.assertEqual(storage.load_session(db, 1).messages[-1]["status"], "interrupted")
        self.assertTrue(self.stream.closed)

    def test_blocked_before_refresh_or_inference(self):
        auth.login()
        self.expire()
        self.http.reset_mock()
        notes = self.path.parent.parent / "reference.md"
        notes.write_text("restricted")
        with self.assertRaises(SystemExit):
            self.cli("ask", "blocked", "--context", str(notes), "--model", "openai/b")
        self.cli("chat", "--temporary", "--model", "openai/b", prompts=["reject", "no"])
        self.http.assert_not_called()

    def test_changed_account_after_confirmation(self):
        auth.login()
        provider = OpenAIProvider(auth="oauth")
        _, before = provider.transmission_info()
        auth.login()
        self.http.reset_mock()
        with self.assertRaisesRegex(ProviderError, "account changed"):
            list(provider.chat([], "b"))
        self.http.assert_not_called()
        self.assertNotEqual(provider.transmission_info()[1], before)

    def test_confirmed_revocation_ends_only_the_matching_session(self):
        auth.login()
        auth.invalidate("an-older-token")
        self.assertEqual(auth.access_token(), "private-access")
        self.http.side_effect = None
        self.http.return_value = httpx.Response(401, headers={"x-request-id": "req_example"},
                                               json={"error": {"code": "refresh_token_invalidated",
                                                               "message": "private-access"}})
        with self.assertRaisesRegex(ProviderError, "login openai") as error:
            OpenAIProvider(auth="oauth").list_models()
        self.assertIn("req_example", str(error.exception))
        self.assertNotIn("private-access", str(error.exception))
        self.assertIn("signed out", auth.status())

    def test_credentials_cannot_be_loaded_as_reference_material(self):
        auth.login()
        self.http.reset_mock()
        with self.assertRaises(SystemExit):
            self.cli("ask", "hello", "--context", str(self.path), "--model", "openai/b")
        self.assertIn("credential files", self.errors.getvalue())
        self.http.assert_not_called()

    def test_damaged_record_fails_closed(self):
        auth.login()
        self.path.write_text('{"ext_agent_host_id":"host","session":{"access_token":"secret"}}')
        with self.assertRaisesRegex(ProviderError, "credential record") as error:
            auth.access_token()
        self.assertNotIn("secret", str(error.exception))

    def test_corvus_rejects_insecure_credential_file(self):
        auth.login()
        self.path.chmod(0o644)
        with self.assertRaisesRegex(ProviderError, "private"):
            auth.access_token()

    def test_invalid_grant_restarts_with_issued_id(self):
        def first_invalid(request):
            self.http.side_effect = self.handle
            return httpx.Response(400, json={"error": "invalid_grant"})

        self.http.side_effect = first_invalid
        auth.login()
        first, second = self.requests
        self.assertEqual(first["client_id"], auth.DYNAMIC)
        self.assertEqual(second["client_id"], "issued")
        self.assertNotIn("agent_name_hint", second)
        self.assertNotEqual(first["nonce"], second["nonce"])

    def test_changed_login_invalidates_interactive_approval(self):
        auth.login()

        def prompts():
            yield "first"
            yield "yes"
            auth.login()
            yield "next"
            yield "no"
            yield "/exit"

        with patch("sys.argv", ["corvus", "chat", "--temporary", "--model", "openai/b"]):
            with patch("sys.stdin.isatty", return_value=True), redirect_stdout(io.StringIO()):
                with patch("builtins.input", side_effect=prompts()):
                    run()
        self.assertEqual(self.errors.getvalue().count("[y/N]"), 2)
        self.assertEqual(sum(call.args[0].url.path.endswith("/responses")
                             for call in self.http.call_args_list), 1)


class CallbackTests(unittest.TestCase):
    def test_browser_redirect_callback_and_cleanup(self):
        from http.client import HTTPConnection

        output = io.StringIO()
        authorization = "https://auth.openai.com/api/accounts/authorize?id_token_hint=private-hint"

        def simulate(link):
            url = urlsplit(link)
            self.assertEqual(url.hostname, "127.0.0.1")
            conn = HTTPConnection(url.hostname, url.port, timeout=3)
            try:
                conn.request("GET", url.path)
                redirect = conn.getresponse()
                self.assertEqual(redirect.status, 302)
                self.assertEqual(redirect.getheader("Location"), authorization)
                redirect.read()
                conn.request("GET", "/auth/callback?code=private-code&state=private-state")
                self.assertEqual(conn.getresponse().status, 200)
            finally:
                conn.close()

        with ThreadPoolExecutor(max_workers=1) as pool:
            with patch("webbrowser.open", side_effect=lambda url: pool.submit(simulate, url)) as launch:
                with redirect_stderr(output):
                    uri, params = browser.receive(lambda _: authorization, timeout=4)
        self.assertEqual(params, {"state": "private-state", "code": "private-code"})
        self.assertNotIn("private", launch.call_args.args[0] + output.getvalue())
        self.assertEqual(urlsplit(uri).path, "/auth/callback")
        with socket.socket() as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            probe.bind(("127.0.0.1", urlsplit(uri).port))

    def test_missing_browser_and_timeout(self):
        output = io.StringIO()
        with patch("webbrowser.open", return_value=False), redirect_stderr(output):
            with self.assertRaisesRegex(ProviderError, "timed out"):
                browser.receive(lambda _: "private-hint", timeout=0)
        self.assertIn("http://127.0.0.1:", output.getvalue())
        self.assertNotIn("private-hint", output.getvalue())

    def test_unavailable_listener(self):
        with patch.object(browser.HTTPServer, "server_bind", side_effect=OSError):
            with self.assertRaisesRegex(ProviderError, "loopback"):
                browser.receive(lambda _: "unused")
