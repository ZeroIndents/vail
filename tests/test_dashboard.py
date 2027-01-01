import json
import sqlite3
from types import SimpleNamespace

import pytest
import vail_dashboard as web
from tools.install_vail_menu import install, LINK


@pytest.fixture
def app(tmp_path):
    cfg = SimpleNamespace(data_dir=str(tmp_path), cameras={
        'DemoA': SimpleNamespace(camera_id='DemoA', zone='zone_a',
                                        bright_threshold=.0041)}, entrance_camera=None,
        frigate_url='http://frigate')
    with sqlite3.connect(tmp_path/'ambient.db') as db:
        db.execute('create table decisions(ts, command, payload)')
        for ts, data in enumerate([
            dict(command='turned on', mode='OCCUPANCY', person_cameras=['DemoA']),
            dict(command='turned off', upper_command='turned on', detections=[{}],
                 command_events=dict(lower='1798692553.103071-1zw7h9')),
            dict(command='would turn on', dry_run=True),
            dict(entrance_command='FAILED to turn on: private details', entrance_mode='OCCUPANCY'),
        ]):
            db.execute('insert into decisions values(?,?,?)', (ts, data.get('command'), json.dumps(data)))
    return web.Dashboard(cfg)


def test_history_filter_and_page_by_decision(app):
    page = app.history(100, '', '', limit=2)
    assert [i['action'] for i in page['items']] == ['failed', 'off', 'on']
    assert 'private' not in json.dumps(page)
    assert '1798692553' not in json.dumps(page)
    assert page['items'][1]['image'] == 'Linked'
    assert app.history(page['before'], '', '')['items'][0]['image'] == 'Time match'
    assert len(app.history(100, 'upper', 'on')['items']) == 1
    counts = app.totals(0)
    assert counts['starts'] == 2 and sum(counts['hourly']) == 1


def test_thumbnail_only_for_logged_event(app, monkeypatch):
    calls = []
    def get(url, **kwargs):
        calls.append(url)
        return SimpleNamespace(status_code=200, content=b'\xff\xd8jpeg')
    monkeypatch.setattr(web.requests, 'get', get)
    assert app.thumbnail(2, 'upper') is None
    assert app.thumbnail(2, 'lower') == b'\xff\xd8jpeg'
    assert calls == ['http://frigate/api/events/1798692553.103071-1zw7h9/thumbnail.jpg']
    assert not list(app.folder.glob('*.jpg'))


def test_ambiguous_legacy_event_has_no_image(app, monkeypatch):
    event = dict(camera='DemoA', label='person', zones=['zone_a'], id='1798692553.1-ab')
    monkeypatch.setattr(web.requests, 'get', lambda *a, **k: SimpleNamespace(
        raise_for_status=lambda: None, json=lambda: [event, event]))
    assert app.thumbnail(1, 'lower') is None


def test_menu_installer_is_idempotent(tmp_path):
    portal = tmp_path/'index.html'
    old = '<a href="/light/status">Light Sensor</a>'
    portal.write_text(old)
    install(portal)
    install(portal)
    assert portal.read_text() == LINK + '\n' + old


def test_no_guess_when_current_command_lacks_an_event_reference():
    data = dict(command="turned on", mode="OCCUPANCY", command_events={},
                person_cameras=["DemoA"])
    item, = web.commands(1, 1, data)
    assert web.public_item(item)["image"] is None


def test_relay_unknown_sets_dashboard_warning(app):
    (app.folder / "controller-status.json").write_text(json.dumps({"upper_mode": "RELAY_UNKNOWN"}))
    assert app.live()["fault"]
