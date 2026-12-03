"""The public release: excluded posts are redacted, the manifest catches changes, results compare with tolerance."""

import json
from pathlib import Path

import pandas as pd
import pytest

from payo_eval.paths import Paths
from payo_eval.release import build_release, compare_results, verify_release


def _jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")


@pytest.fixture
def study(tmp_path: Path) -> Paths:
    gold = tmp_path / "gold"
    (gold / "emotion-recognition").mkdir(parents=True)
    pd.DataFrame({"post_id": ["a", "b", "c"], "arm": ["culture"] * 3}).to_csv(gold / "sample_posts.csv", index=False)
    pd.DataFrame({"post_id": ["a", "b", "c"], "exclude_flag": ["no", "yes", "no"]}).to_csv(
        gold / "emotion-recognition" / "annotations_adjudicated.csv", index=False)
    _jsonl(gold / "advice-generation" / "replies_m_p0.jsonl",
           [{"post_id": p, "task": "advice-p0", "raw_output": f"reply to {p}", "reply_words": 3} for p in "abc"])
    _jsonl(gold / "emotion-recognition" / "predictions_m.jsonl",
           [{"post_id": p, "task": "recognition", "raw_output": "{}"} for p in "abc"])
    (gold / ".gitkeep").touch()
    silver = tmp_path / "silver.parquet"
    pd.DataFrame({"post_id": ["a", "b", "c", "d"], "context": ["ta", "tb", "tc", "td"]}).to_parquet(silver)
    return Paths(gold=gold, work=tmp_path / "work", silver=silver, results=tmp_path / "results",
                 figures=tmp_path / "figures", config=tmp_path / "config.toml",
                 pilot_posts=tmp_path / "pilot.csv", pilot_dir=tmp_path / "pilot")


def test_release_redacts_excluded_posts_and_verifies(study: Paths, tmp_path: Path) -> None:
    folder = build_release(study, tmp_path / "out", "v0")
    posts = pd.read_parquet(folder / "posts.parquet")
    assert posts["post_id"].tolist() == ["a", "c"]  # excluded "b" and out-of-sample "d" have no text
    replies = [json.loads(line) for line in (folder / "gold/advice-generation/replies_m_p0.jsonl").open()]
    redacted = {r["post_id"]: r for r in replies}
    assert redacted["b"]["raw_output"] is None and redacted["b"]["redacted"] == "excluded_post"
    assert redacted["a"]["raw_output"] == "reply to a" and redacted["b"]["reply_words"] == 3
    preds = (folder / "gold/emotion-recognition/predictions_m.jsonl").read_text()
    assert preds.count('"raw_output": "{}"') == 3  # recognition outputs are labels, kept
    assert not (folder / "gold/.gitkeep").exists()
    assert verify_release(folder) == []

    (folder / "posts.parquet").write_bytes(b"tampered")
    (folder / "extra.csv").write_text("x\n")
    assert sorted(verify_release(folder)) == ["changed: posts.parquet", "not in manifest: extra.csv"]


def test_release_refuses_to_overwrite(study: Paths, tmp_path: Path) -> None:
    build_release(study, tmp_path / "out", "v0")
    with pytest.raises(SystemExit):
        build_release(study, tmp_path / "out", "v0")
    build_release(study, tmp_path / "out", "v0", force=True)


def test_compare_results_tolerates_float_noise_only(tmp_path: Path) -> None:
    ref, new = tmp_path / "ref", tmp_path / "new"
    for root, value in [(ref, 0.123456789), (new, 0.123456789 + 1e-12)]:
        (root / "t").mkdir(parents=True)
        pd.DataFrame({"model": ["gemma"], "acc": [value]}).to_csv(root / "t" / "m.csv", index=False)
    assert compare_results(ref, new) == (1, [])

    pd.DataFrame({"model": ["gemma"], "acc": [0.2]}).to_csv(new / "t" / "m.csv", index=False)
    pd.DataFrame({"x": [1]}).to_csv(new / "t" / "extra.csv", index=False)
    n, problems = compare_results(ref, new)
    assert n == 1 and len(problems) == 2
