from sit_fuse.qc.ledger import QCLedger


def test_allowed_uses_cache_and_sees_updates():
    led = QCLedger()
    for i in range(50):
        led.add(f"s{i}", "x", "radiometry", "accepted" if i % 2 else "rejected")
    assert led.allowed("s1") and not led.allowed("s0") and not led.allowed("missing")
    first = led._scn
    assert led.allowed("s3") and led._scn is first          # no rebuild between calls
    led.add("s1", "x", "radiometry", "rejected")             # replacing a row invalidates the cache
    assert not led.allowed("s1")
    assert len(led.scenes()) == 50
