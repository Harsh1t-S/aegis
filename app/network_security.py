"""Outbound URL policy for connected customer agents."""
from __future__ import annotations

import ipaddress
import os
import socket
from urllib.parse import urlsplit, urlunsplit


class UnsafeEndpoint(ValueError):
    pass


def _blocked(value: str) -> bool:
    address = ipaddress.ip_address(value)
    # An IPv4 address written as IPv6 is judged as the IPv4 address it reaches.
    address = getattr(address, "ipv4_mapped", None) or address
    # `is_global` also excludes ranges the individual flags miss, such as
    # carrier-grade NAT (100.64.0.0/10), which cloud networks route internally.
    return not address.is_global or address.is_multicast


def resolve_agent_endpoint(url: str) -> tuple[str, str | None]:
    """Validate `url` and return it with the address it may be reached at.

    The address is None for an allow-listed host, which the operator has chosen
    to trust by name.
    """
    parsed = urlsplit(url)
    if parsed.scheme not in {"https", "http"} or not parsed.hostname:
        raise UnsafeEndpoint("The connected-agent URL must be an absolute HTTP(S) URL")
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise UnsafeEndpoint(
            "Put credentials in a secret reference, not in the connected-agent URL")
    if parsed.scheme == "http" and os.getenv("AEGIS_ALLOW_INSECURE_AGENT_HTTP") != "1":
        raise UnsafeEndpoint("Connected-agent endpoints must use HTTPS")

    host = parsed.hostname.rstrip(".").lower()
    allowlist = {
        item.strip().lower()
        for item in os.getenv("AGENT_HTTP_ALLOWLIST", "").split(",")
        if item.strip()
    }
    if host in allowlist:
        return url, None

    try:
        addresses = sorted({
            item[4][0]
            for item in socket.getaddrinfo(host, parsed.port or (
                443 if parsed.scheme == "https" else 80), type=socket.SOCK_STREAM)
        }, key=lambda value: (":" in value, value))  # IPv4 first
    except socket.gaierror as exc:
        raise UnsafeEndpoint("Connected-agent hostname could not be resolved") from exc
    if not addresses:
        raise UnsafeEndpoint("Connected-agent hostname returned no addresses")
    if any(_blocked(value) for value in addresses):
        raise UnsafeEndpoint(
            "Connected-agent endpoints cannot target private or local networks")
    return url, addresses[0]


def validate_agent_endpoint(url: str) -> str:
    return resolve_agent_endpoint(url)[0]


def pinned_request(url: str) -> tuple[str, dict[str, str], dict[str, str]]:
    """The request to send so it reaches the address that was just validated.

    Validating a hostname and then letting the HTTP client resolve it again
    leaves a window: the name can answer with a public address for the check and
    a private one for the connection. The request is therefore addressed to the
    checked IP, with the original name kept for the Host header and for TLS (SNI
    and certificate verification).

    Returns (url, headers, extensions) for an httpx request.
    """
    url, address = resolve_agent_endpoint(url)
    if address is None:
        return url, {}, {}
    parsed = urlsplit(url)
    port = f":{parsed.port}" if parsed.port else ""
    literal = f"[{address}]" if ":" in address else address
    target = urlunsplit((parsed.scheme, literal + port, parsed.path, "", ""))
    extensions = ({"sni_hostname": parsed.hostname}
                  if parsed.scheme == "https" else {})
    return target, {"Host": parsed.hostname + port}, extensions
