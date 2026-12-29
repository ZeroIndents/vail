from tools.ambient_report import summarize


def test_bands_ignore_extremes_and_use_separate_solar_ranges():
    rows = [(100+i, .01 + .001*i, -7) for i in range(100)]
    rows.extend((200+i, .50 + .002*i, 45) for i in range(100))
    rows.extend([(400, 0, -7), (500, 1, 50)])
    result = summarize(rows)
    assert result["thresholds"] == dict(very_dark=.014, dark=.034, slightly_bright=.51, bright=.60)
    assert result["max"]["luma"] == 1


def test_exterior_excludes_bright_twilight_and_refuses_overlapping_bands():
    rows = [(100+i, .01*i, 4) for i in range(25)] + [(200+i, .002*i, 45) for i in range(25)]
    assert summarize(rows, exterior=True)["status"] == "insufficient solar coverage"
    assert "thresholds" not in summarize(rows)
