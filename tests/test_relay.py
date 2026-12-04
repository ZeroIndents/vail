from types import SimpleNamespace

import pytest

from relay import Relay, ON, OFF


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


class Session:
    def __init__(self):
        self.state = "off"
        self.get_status = 200
        self.post_status = 200
        self.post_exc = None
        self.posts = []

    def get(self, url, **kw):
        return SimpleNamespace(status_code=self.get_status, json=lambda: {"state": self.state})

    def post(self, url, **kw):
        self.posts.append(url)
        if self.post_exc:
            raise self.post_exc
        return SimpleNamespace(status_code=self.post_status)


@pytest.fixture
def env():
    clk, ses = Clock(), Session()
    r = Relay("http://ha", "tok", "switch.x", "Stairs", cooldown=5, verify_seconds=15,
              session=ses, clock=clk)
    return r, ses, clk


def test_first_refresh_not_manual(env):
    r, ses, clk = env
    assert r.refresh() == OFF
    assert r.manual_change_at is None


def test_manual_change_detected(env):
    r, ses, clk = env
    r.refresh()
    ses.state = "on"
    clk.t += 5
    assert r.refresh() == ON
    assert r.manual_change_at == clk.t and r.manual_active(600)
    clk.t += 600
    assert not r.manual_active(600)


def test_unavailable_blip_is_not_manual(env):
    r, ses, clk = env
    r.refresh()
    ses.state = "unavailable"
    r.refresh()
    ses.state = "off"
    r.refresh()
    assert r.manual_change_at is None


def test_unavailable_then_different_state_is_manual(env):
    r, ses, clk = env
    r.refresh()
    ses.state = "unavailable"
    r.refresh()
    ses.state = "on"
    r.refresh()
    assert r.manual_change_at is not None


def test_command_confirms_immediately(env):
    r, ses, clk = env
    r.refresh()
    assert r.command(ON)
    ses.state = "on"
    clk.t += 1
    assert r.refresh() == ON
    assert r._pending is None and r.fault == "" and r.manual_change_at is None


def test_pending_mismatch_propagating_then_fault(env):
    r, ses, clk = env
    r.refresh()
    r.command(ON)
    clk.t += 5
    assert r.refresh() == ON            # command() set state; HA still says off: propagating
    assert r._pending is not None and r.fault == ""
    clk.t += 11
    assert r.refresh() == OFF
    assert r._pending is None and "commanded 'on'" in r.fault
    assert r.manual_change_at is None


def test_fault_cleared_by_later_confirmation(env):
    r, ses, clk = env
    r.refresh()
    r.command(ON)
    clk.t += 20
    r.refresh()
    assert r.fault
    r.command(ON)
    ses.state = "on"
    clk.t += 1
    r.refresh()
    assert r.fault == ""


def test_command_exception_keeps_pending(env):
    r, ses, clk = env
    r.refresh()
    ses.post_exc = OSError("timeout")
    assert r.command(ON) is False
    assert r._pending is not None and "may have failed" in r.fault
    assert r.last_command_at == clk.t and r.in_cooldown()
    ses.state = "on"                    # HA executed it after all
    clk.t += 2
    r.refresh()
    assert r.manual_change_at is None and r.fault == ""


def test_command_http_error_clears_pending(env):
    r, ses, clk = env
    ses.post_status = 500
    assert r.command(ON) is False
    assert r._pending is None and "HTTP 500" in r.fault
    assert r.last_command_at == clk.t


def test_cooldown(env):
    r, ses, clk = env
    r.command(ON)
    assert r.in_cooldown()
    clk.t += 5
    assert not r.in_cooldown()


def test_refresh_http_error_keeps_state(env):
    r, ses, clk = env
    r.refresh()
    ses.get_status = 503
    assert r.refresh() == OFF and r.last_error == "HTTP 503"
