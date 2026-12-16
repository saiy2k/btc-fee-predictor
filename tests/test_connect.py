"""data.connect: a site's next address is asked when one fails, without a network."""

import socket

import httpx
import pytest

from data.connect import connect


@pytest.fixture
def line(monkeypatch):
    """Three addresses; `down` names the silent ones, `asked` is every call made."""
    state = {"down": {"10.0.0.1"}, "asked": []}

    def handle(self, request):
        state["asked"].append(request)
        if request.url.host in state["down"]:
            raise httpx.ConnectTimeout("silent", request=request)
        return httpx.Response(200, text="980407", request=request)

    monkeypatch.setattr(socket, "getaddrinfo", lambda host, port, **kw: [
        (0, 0, 0, "", (ip, port)) for ip in ("10.0.0.1", "10.0.0.2", "2001:db8::3")])
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", handle)
    return state


def test_a_silent_address_is_passed_over_and_then_left_at_the_back(line):
    with connect(30) as c:
        assert c.get("https://mempool.space/api/blocks/tip/height").text == "980407"
        assert [r.url.host for r in line["asked"]] == ["10.0.0.1", "10.0.0.2"]
        c.get("https://mempool.space/api/blocks/tip/height")
        assert line["asked"][-1].url.host == "10.0.0.2" and len(line["asked"]) == 3
        line["down"] = {"10.0.0.1", "10.0.0.2"}
        c.get("https://mempool.space/api/blocks/tip/height")
        assert line["asked"][-1].url.host == "2001:db8::3"


def test_the_server_still_hears_the_sites_own_name(line):
    with connect(30) as c:
        c.get("https://mempool.space/api/v1/blocks/5")
    r = line["asked"][-1]
    assert r.headers["Host"] == "mempool.space" and r.extensions["sni_hostname"] == "mempool.space"
    assert r.url.raw_path == b"/api/v1/blocks/5"


def test_an_error_if_nobody_answers_or_the_name_is_unknown(line, monkeypatch):
    line["down"] = {"10.0.0.1", "10.0.0.2", "2001:db8::3"}
    with connect(30) as c, pytest.raises(httpx.ConnectTimeout):
        c.get("https://mempool.space/")

    def unknown(*a, **kw):
        raise socket.gaierror(8, "nodename nor servname provided")
    monkeypatch.setattr(socket, "getaddrinfo", unknown)
    with connect(30) as c, pytest.raises(httpx.ConnectError):
        c.get("https://mempool.space/")
