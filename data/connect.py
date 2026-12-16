"""The connection the block fetchers use: when one of a site's addresses fails, the next one is asked.

mempool.space has eight servers, each at its own address (docs/beat-mempool-core-log.md, section 22). An ordinary
connection goes to the first address the computer is given. If that server takes the call and then says nothing, it
fails, however often it is repeated. On 16 December 2026 that stopped the 12:20 UTC retrain.
"""

from __future__ import annotations

import socket

import httpx


class AnyAddress(httpx.HTTPTransport):
    def __init__(self, **kw):
        super().__init__(**kw)
        self.ways: dict[str, list[str]] = {}      # site -> its addresses, the one to ask first in front

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        host = request.url.host
        if host not in self.ways:
            try:
                found = socket.getaddrinfo(host, request.url.port or 443, type=socket.SOCK_STREAM)
            except OSError as e:
                raise httpx.ConnectError(str(e), request=request) from e
            self.ways[host] = list(dict.fromkeys(a[4][0] for a in found))
        ways = self.ways[host]
        for i, ip in enumerate(ways):
            try:
                r = super().handle_request(httpx.Request(
                    request.method, request.url.copy_with(host=ip), headers=request.headers, stream=request.stream,
                    extensions={**request.extensions, "sni_hostname": host}))
            except httpx.TransportError as e:
                error = e
                continue
            if i:
                self.ways[host] = ways[i:] + ways[:i]      # a new list, so other threads keep counting on theirs
            return r
        raise error


def connect(timeout: float, workers: int = 1) -> httpx.Client:
    """5 s to connect, since a silent server should not cost more before the next one is asked."""
    limits = httpx.Limits(max_connections=workers, max_keepalive_connections=workers)
    return httpx.Client(timeout=httpx.Timeout(timeout, connect=5), transport=AnyAddress(limits=limits),
                        headers={"User-Agent": "python-httpx"})
