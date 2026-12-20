"""A competing controller must stop before initializing network clients."""
import fcntl
from types import SimpleNamespace

import pytest

import main


def test_duplicate_controller_exits_before_start(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(main.settings_mod, "load", lambda _: SimpleNamespace(data_dir=tmp_path))
    monkeypatch.setattr(main, "Service", lambda *a, **kw: pytest.fail("started second controller"))
    with (tmp_path / "controller.lock").open("a") as owner:
        fcntl.flock(owner, fcntl.LOCK_EX)
        with pytest.raises(SystemExit) as exc:
            main.main([])
    assert exc.value.code == 2
    assert "already owns" in capsys.readouterr().err
