"""Short-lived, loopback-only browser handoff for ChatGPT sign-in."""

import secrets
import sys
import time
import webbrowser
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, urlsplit

from ..providers.base import ProviderError

CALLBACK = "/auth/callback"


def receive(build_url: Callable[[str], str], timeout: float = 300) -> tuple[str, dict[str, str]]:
    # Keep the actual authorization URL (including any ID token) out of argv and stderr.
    start = "/start/" + secrets.token_urlsafe(32)
    result = None

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass  # Never print callback URLs, even on invalid HTTP requests.

        def do_GET(self):
            nonlocal result
            if self.headers.get_all("Host") != [host]:
                self.send_error(400)
                return
            if self.path == start:
                self.send_response(302)
                self.send_header("Location", authorization)
            elif self.path.startswith(CALLBACK + "?"):
                try:
                    params = parse_qs(urlsplit(self.path).query, keep_blank_values=True,
                                      strict_parsing=True, max_num_fields=32)
                    if any(len(values) != 1 for values in params.values()):
                        raise ValueError
                    result = {key: values[0] for key, values in params.items()}
                except ValueError:
                    result = {}
                self.send_response(200)
            else:
                self.send_error(404)
                return
            self.send_header("Cache-Control", "no-store")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Content-Type", "text/plain")
            self.end_headers()
            if result is not None:
                self.wfile.write(b"Return to Corvus in your terminal to check sign-in.")

    class Listener(HTTPServer):
        def get_request(self):
            connection, address = super().get_request()
            connection.settimeout(2)
            return connection, address

        def handle_error(self, request, client_address):
            pass  # A disconnected browser must not produce a traceback with request data.

    try:
        server = Listener(("127.0.0.1", 0), Handler)
    except OSError:
        raise ProviderError("Cannot start sign-in. Check loopback port availability.") from None
    with server:
        host = f"127.0.0.1:{server.server_port}"
        redirect = f"http://{host}{CALLBACK}"
        authorization = build_url(redirect)
        link = f"http://{host}{start}"
        try:
            launched = webbrowser.open(link)
        except (webbrowser.Error, OSError):
            launched = False
        if not launched:
            print(f"Open this temporary link in your browser on this computer: {link}",
                  file=sys.stderr)
        deadline = time.monotonic() + timeout
        while result is None:
            server.timeout = deadline - time.monotonic()
            if server.timeout <= 0:
                raise ProviderError("ChatGPT sign-in timed out. Run corvus login openai again.")
            server.handle_request()
        return redirect, result
