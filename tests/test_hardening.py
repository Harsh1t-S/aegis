import asyncio
import socket

import httpx
import pytest

from app.adapters import HttpAgentAdapter
from app.auth import Principal
from app.network_security import UnsafeEndpoint, pinned_request, validate_agent_endpoint
from app.rate_limit import SlidingWindow, limit_for, throttle


def _resolves_to(monkeypatch, address: str) -> None:
    family = socket.AF_INET6 if ":" in address else socket.AF_INET
    monkeypatch.setattr(
        "app.network_security.socket.getaddrinfo",
        lambda *_args, **_kwargs: [(family, socket.SOCK_STREAM, 6, "", (address, 443))])


@pytest.mark.parametrize("address", [
    "100.64.1.1",          # carrier-grade NAT, routed inside cloud networks
    "::ffff:10.0.0.5",     # a private IPv4 address written as IPv6
    "169.254.169.254",     # instance metadata
    "224.0.0.1",           # multicast
])
def test_non_public_addresses_are_rejected(monkeypatch, address):
    monkeypatch.delenv("AGENT_HTTP_ALLOWLIST", raising=False)
    _resolves_to(monkeypatch, address)
    with pytest.raises(UnsafeEndpoint):
        validate_agent_endpoint("https://agent.example.com/run")


def test_connected_agent_request_goes_to_the_validated_address(monkeypatch):
    monkeypatch.delenv("AGENT_HTTP_ALLOWLIST", raising=False)
    _resolves_to(monkeypatch, "93.184.216.34")
    assert pinned_request("https://agent.example.com:8443/run") == (
        "https://93.184.216.34:8443/run",
        {"Host": "agent.example.com:8443"},
        {"sni_hostname": "agent.example.com"},
    )

    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["host"] = request.url.host
        seen["header"] = request.headers["host"]
        seen["sni"] = request.extensions.get("sni_hostname")
        return httpx.Response(200, json={"type": "final", "content": "done"})

    original = httpx.AsyncClient
    monkeypatch.setattr("app.adapters.httpx.AsyncClient", lambda **kwargs: original(
        transport=httpx.MockTransport(handler), **kwargs))

    async def run():
        adapter = HttpAgentAdapter("https://agent.example.com/run")
        try:
            return await adapter.next_action([{"role": "user", "content": "hi"}], {})
        finally:
            await adapter.aclose()

    assert asyncio.run(run()) == {"type": "final", "content": "done"}
    # The name is only used for the Host header and TLS; the socket goes to the
    # address that passed the check.
    assert seen == {"host": "93.184.216.34", "header": "agent.example.com",
                    "sni": "agent.example.com"}


def test_expensive_routes_are_throttled_per_caller():
    assert limit_for("POST", "/api/agents/abc/evaluate")[1] == 20
    assert limit_for("GET", "/api/agents/abc/evaluate") is None
    assert limit_for("GET", "/api/evaluations/abc/progress") is None

    window = SlidingWindow()
    assert window.retry_after("caller", 2) is None
    assert window.retry_after("caller", 2) is None
    assert window.retry_after("caller", 2) > 0
    assert window.retry_after("someone-else", 2) is None

    local = Principal(user_id="local", auth_type="local")
    assert all(throttle("POST", "/api/agents/abc/evaluate", local) is None
               for _ in range(50))
    user = Principal(user_id="throttle-test-user")
    waits = [throttle("POST", "/api/agents/abc/evaluate", user) for _ in range(21)]
    assert waits[:20] == [None] * 20 and waits[20] > 0


def test_shared_secret_sessions_are_verified_once_per_minute(monkeypatch):
    from app import auth

    calls = []

    def get(url, **_kwargs):
        calls.append(url)
        return httpx.Response(200, json={"id": "user-1", "email": "a@example.com"})

    monkeypatch.setenv("SUPABASE_PUBLISHABLE_KEY", "publishable")
    monkeypatch.setattr(auth.httpx, "get", get)
    auth._LEGACY_SESSIONS.clear()
    first = auth._verify_legacy_token("legacy-token", "https://project.supabase.co")
    second = auth._verify_legacy_token("legacy-token", "https://project.supabase.co")
    assert first == second == {"sub": "user-1", "email": "a@example.com",
                               "role": "authenticated"}
    assert len(calls) == 1
    auth._verify_legacy_token("another-token", "https://project.supabase.co")
    assert len(calls) == 2
    auth._LEGACY_SESSIONS.clear()


def test_cors_only_trusts_this_products_deployments(client):
    def allowed(origin: str) -> bool:
        response = client.options("/api/agents", headers={
            "Origin": origin, "Access-Control-Request-Method": "GET"})
        return response.headers.get("access-control-allow-origin") == origin

    assert allowed("https://agent-aegis.vercel.app")
    assert allowed("https://aegis-dashboard-git-main-harsh1t.vercel.app")
    assert allowed("http://localhost:5173")
    assert not allowed("https://someone-else.vercel.app")


def test_invitation_is_emailed_when_delivery_is_configured(client, monkeypatch):
    sent = []

    def post(url, **kwargs):
        sent.append((url, kwargs["json"]))
        return httpx.Response(200, json={"id": "email_1"},
                              request=httpx.Request("POST", url))

    monkeypatch.setenv("RESEND_API_KEY", "re_test")
    monkeypatch.setenv("RESEND_FROM_EMAIL", "Aegis <team@example.com>")
    monkeypatch.setenv("APP_URL", "https://app.example.com")
    monkeypatch.setattr("app.notifications.httpx.post", post)

    invited = client.post("/api/invitations", json={
        "email": "invitee@example.com", "role": "member"})
    assert invited.status_code == 201
    body = invited.json()
    try:
        assert body["delivery"] == "email"
        assert body["inviteUrl"].startswith("https://app.example.com/accept-invite?token=")
        assert len(sent) == 1
        assert sent[0][1]["to"] == ["invitee@example.com"]
        assert body["inviteUrl"] in sent[0][1]["html"]

        # Without a public address the link cannot be emailed; it is handed back.
        monkeypatch.delenv("APP_URL")
        again = client.post("/api/invitations", json={
            "email": "invitee@example.com", "role": "member"}).json()
        assert again["delivery"] == "manual"
        assert len(sent) == 1
        body = again
    finally:
        client.delete(f"/api/invitations/{body['id']}")
