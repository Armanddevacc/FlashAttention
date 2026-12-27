from application.budget import pick_resolutions


def record(attention, tokens, ms, status="ok"):
    return {"attention": attention, "tokens": tokens, "status": status, "latency_ms": {"mean": ms}}


def test_the_largest_resolution_under_the_budget_wins_per_attention():
    records = [record("naive", 2048, 40), record("naive", 4608, 120), record("flash", 4608, 70),
               record("flash", 8192, 160), record("flash", 2048, 20)]
    best = pick_resolutions(records, budget_ms=100)
    assert best["naive"]["tokens"] == 2048
    assert best["flash"]["tokens"] == 4608


def test_an_attention_that_never_fits_or_ran_out_of_memory_is_absent():
    records = [record("naive", 2048, 140), record("sdpa", 2048, 0, status="oom")]
    assert pick_resolutions(records, budget_ms=100) == {}
