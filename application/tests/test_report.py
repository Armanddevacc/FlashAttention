from application.commands.report import FAIL, PASS, scorecard


def latency(attention, tokens, ms, mib):
    return {"model": "small", "attention": attention, "tokens": tokens, "resolution": [512, tokens * 2], "status": "ok",
            "latency_ms": {"mean": ms}, "peak_memory_mib": mib}


def verdicts(rows):
    return {what: verdict for what, _, verdict, _ in rows}


def test_flash_faster_than_naive_and_reaching_more_pixels_under_budget_passes():
    records = [latency("naive", 100, 80, 900), latency("naive", 200, 150, 3000),
               latency("flash", 100, 40, 100), latency("flash", 200, 90, 200)]
    rows = verdicts(scorecard(records, [], [], [], {}))
    assert rows["Speed and memory, EoMT-small, 200 tokens"] == PASS
    assert rows["Resolution under 100 ms, EoMT-small"] == PASS


def test_slower_kernel_fails_and_a_missing_measurement_is_not_invented():
    records = [latency("naive", 100, 40, 900), latency("flash", 100, 80, 100)]
    rows = verdicts(scorecard(records, [], [], [], {}))
    assert rows["Speed and memory, EoMT-small, 100 tokens"] == FAIL
    assert rows["Kernel accuracy"] == "n/a"
