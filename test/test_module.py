def test_version(pxest):
    assert pxest.version()[0].isdigit()
