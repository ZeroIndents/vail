import os

import pytest
import yaml

import settings
from settings import ConfigError

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG = os.path.join(REPO, "config.yaml")


@pytest.fixture(autouse=True)
def token(monkeypatch):
    monkeypatch.setenv("HA_TOKEN", "x")


def variant(tmp_path, mutate):
    with open(CONFIG) as f:
        raw = yaml.safe_load(f)
    mutate(raw)
    p = tmp_path / "config.yaml"
    p.write_text(yaml.safe_dump(raw))
    return str(p)


def test_repo_config_loads():
    s = settings.load(CONFIG)
    assert s.ha_token == "x"
    assert set(s.cameras) == {"DemoA", "DemoB", "DemoC"}
    assert s.cameras["DemoA"].zone == "zone_a"
    assert s.evening_on_min == 17 * 60 + 30 and s.morning_off_min == 6 * 60 + 15
    assert s.entrance_rule == "night_only"


def test_variant_roundtrip_loads(tmp_path):
    assert settings.load(variant(tmp_path, lambda r: None)).staircase_entity


def test_bad_polygon(tmp_path):
    def m(r):
        r["cameras"]["DemoA"]["stair_polygon"] = [[0, 0], [1, 1]]
    with pytest.raises(ConfigError):
        settings.load(variant(tmp_path, m))


def test_polygon_out_of_range(tmp_path):
    def m(r):
        r["cameras"]["DemoA"]["zone_polygon"] = [[0, 0], [2, 0], [1, 1]]
    with pytest.raises(ConfigError):
        settings.load(variant(tmp_path, m))


def test_dark_ge_bright(tmp_path):
    def m(r):
        r["cameras"]["DemoA"]["dark_threshold"] = 0.3
    with pytest.raises(ConfigError):
        settings.load(variant(tmp_path, m))


@pytest.mark.parametrize("bad", ["25:00", "abc", "7", "12:61x"])
def test_bad_hhmm(tmp_path, bad):
    def m(r):
        r["schedule"]["evening_on"] = bad
    with pytest.raises(ConfigError):
        settings.load(variant(tmp_path, m))


def test_missing_token(tmp_path, monkeypatch):
    monkeypatch.delenv("HA_TOKEN")
    with pytest.raises(ConfigError, match="token"):
        settings.load(variant(tmp_path, lambda r: None))


def test_bad_entrance_rule(tmp_path):
    def m(r):
        r["switches"]["entrance"]["rule"] = "sometimes"
    with pytest.raises(ConfigError):
        settings.load(variant(tmp_path, m))


def test_no_cameras(tmp_path):
    with pytest.raises(ConfigError):
        settings.load(variant(tmp_path, lambda r: r.update(cameras={})))


def test_slug():
    assert settings.slug("  3rd Floor-Stairs ") == "DemoC_stairs"


def test_duplicate_zone_names(tmp_path):
    def m(r):
        r["cameras"]["DemoB"]["zone"] = r["cameras"]["DemoA"]["zone"]
    with pytest.raises(ConfigError, match="unique"):
        settings.load(variant(tmp_path, m))


def test_ha_url_required(tmp_path):
    with pytest.raises(ConfigError):
        settings.load(variant(tmp_path, lambda r: r["home_assistant"].update(url="")))


def test_mqtt_broker_required_when_enabled(tmp_path):
    with pytest.raises(ConfigError):
        settings.load(variant(tmp_path, lambda r: r["mqtt"].update(enabled=True, broker="")))


def test_mqtt_broker_not_required_when_disabled(tmp_path):
    s = settings.load(variant(tmp_path, lambda r: r["mqtt"].update(enabled=False, broker="")))
    assert s.mqtt_enabled is False


def test_repo_config_has_mqtt_disabled_until_own_login():
    assert settings.load(CONFIG).mqtt_enabled is False


def test_mqtt_refuses_shared_frigate_login(tmp_path):
    # The broker uses the username as client id: logging in as 'frigate' would kick Frigate.
    with pytest.raises(ConfigError, match="frigate"):
        settings.load(variant(tmp_path, lambda r: r["mqtt"].update(
            enabled=True, username="demo", password="pw")))


def test_mqtt_login_from_secrets(tmp_path):
    path = variant(tmp_path, lambda r: r["mqtt"].update(enabled=True, username="frigate"))
    (tmp_path / "secrets.yaml").write_text("mqtt_username: staircase\nmqtt_password: pw\n")
    s = settings.load(path)
    assert (s.mqtt_username, s.mqtt_password) == ("staircase", "pw")


def test_min_person_score_above_one(tmp_path):
    with pytest.raises(ConfigError):
        settings.load(variant(tmp_path, lambda r: r["frigate"].update(min_person_score=1.5)))


@pytest.mark.parametrize("q", [0.5, 0.9])
def test_quantile_must_be_below_half(tmp_path, q):
    with pytest.raises(ConfigError):
        settings.load(variant(tmp_path, lambda r: r["ml"].update(quantile=q)))
