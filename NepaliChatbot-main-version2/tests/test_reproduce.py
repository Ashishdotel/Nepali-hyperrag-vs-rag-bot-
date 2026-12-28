import os

from evaluation import reproduce


def test_refuses_the_original_store(capsys):
    assert reproduce.main(["--run", "--store-dir", os.path.join("data", "eval_store")]) == 1


def test_plan_uses_frozen_systems_and_repro_names():
    steps = reproduce.plan()
    runs = [cmd for _, cmd in steps if "evaluation.run_eval" in cmd]
    assert runs and all("--systems-config" in c for c in runs)
    assert all(c[c.index("--name") + 1].startswith("repro-") for c in runs)
    gen = [cmd for g, cmd in steps if g == "generation"]
    assert gen and "--no-generate" not in gen[0]
    assert all("--no-generate" in c for g, c in steps if g not in ("generation", "index", "analysis"))
