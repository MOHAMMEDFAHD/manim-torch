from _film import to_webvtt


def test_webvtt_format():
    text = to_webvtt([(0.0, "first"), (2.5, "second")], end=61.25)
    assert text.splitlines()[:3] == ["WEBVTT", "", "1"]
    assert "00:00:00.000 --> 00:00:02.500\nfirst" in text
    assert "00:00:02.500 --> 00:01:01.250\nsecond" in text
