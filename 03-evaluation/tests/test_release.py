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
    pd.DataFrame({"post_id": ["a", "b", "c"], "arm": ["culture"] * 3, "post_length_words": 50}).to_csv(
        gold / "sample_posts.csv", index=False)
    pd.DataFrame({"post_id": ["a", "b", "c"], "exclude_flag": ["no", "yes", "no"],
                  "primary_emotion": ["tampo", "hiya", "worry"], "emotion_final": ["sama_ng_loob", "hiya", "worry"],
                  "emotion_type": ["culture_bound", "culture_bound", "shared"], "cultural_concept": "none",
                  "expression": "implicit", "domain": "family", "need_type": "emotional",
                  "label_source": ["single", "single", "adjudicated"]}).to_csv(
        gold / "emotion-recognition" / "annotations_adjudicated.csv", index=False)
    _jsonl(gold / "advice-generation" / "replies_m_p0.jsonl",
           [{"post_id": p, "task": "advice-p0", "raw_output": f"reply to {p}", "reply_words": 3} for p in "abc"])
    _jsonl(gold / "emotion-recognition" / "predictions_m.jsonl",
           [{"post_id": p, "task": "recognition", "raw_output": "{}"} for p in "abc"])
    (gold / ".gitkeep").touch()
    silver = tmp_path / "silver.parquet"
    pd.DataFrame({"post_id": ["a", "b", "c", "d"], "problem_goal": ["pa", "pb", "pc", "pd"],
                  "context": ["ta", "tb", "tc", "td"], "previous_attempts": [None, None, "xc", None],
                  "reply_body": ["ra", "rb", "rc", "rd"]}).to_parquet(silver)
    return Paths(gold=gold, work=tmp_path / "work", silver=silver, results=tmp_path / "results",
                 figures=tmp_path / "figures", config=tmp_path / "config.toml",
                 pilot_posts=tmp_path / "pilot.csv", pilot_dir=tmp_path / "pilot")


def test_release_redacts_excluded_posts_and_verifies(study: Paths, tmp_path: Path) -> None:
    folder = build_release(study, tmp_path / "out", "v0")
    test = pd.read_parquet(folder / "data" / "test.parquet")
    assert test["post_id"].tolist() == ["a", "c"]  # excluded "b" and out-of-sample "d" have no text
    assert test["emotion"].tolist() == ["sama_ng_loob", "worry"]  # scoring label, merges applied
    assert test["emotion_original"].tolist() == ["tampo", "worry"]
    assert test.loc[1, "text"] == "Problem/Goal: pc\n\nContext: tc\n\nPrevious Attempts: xc"  # as the models saw it
    assert test["reply_body"].tolist() == ["ra", "rc"] and test["label_source"].tolist() == ["single", "adjudicated"]
    replies = [json.loads(line) for line in (folder / "gold/advice-generation/replies_m_p0.jsonl").open()]
    redacted = {r["post_id"]: r for r in replies}
    assert redacted["b"]["raw_output"] is None and redacted["b"]["redacted"] == "excluded_post"
    assert redacted["a"]["raw_output"] == "reply to a" and redacted["b"]["reply_words"] == 3
    preds = (folder / "gold/emotion-recognition/predictions_m.jsonl").read_text()
    assert preds.count('"raw_output": "{}"') == 3  # recognition outputs are labels, kept
    assert not (folder / "gold/.gitkeep").exists()
    assert (folder / "codebook" / "codebook.md").exists() and (folder / "prompts" / "README.md").exists()
    assert verify_release(folder) == []

    (folder / "data" / "test.parquet").write_bytes(b"tampered")
    (folder / "extra.csv").write_text("x\n")
    assert sorted(verify_release(folder)) == ["changed: data/test.parquet", "not in manifest: extra.csv"]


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


def test_benchmark_scores_a_new_model_like_the_paper(study: Paths) -> None:
    from payo_eval.benchmark import score_frame  # noqa: PLC0415

    er = study.gold / "emotion-recognition"
    pd.DataFrame({"post_id": ["a", "b", "c", "d"], "exclude_flag": ["no", "yes", "no", "no"],
                  "primary_emotion": ["tampo", "hiya", "worry", "hiya"], "emotion_final": ["sama_ng_loob", "hiya", "worry", "hiya"],
                  "emotion_type": ["culture_bound", "culture_bound", "shared", "culture_bound"],
                  "cultural_concept": ["none", "hiya", "none", "hiya"], "expression": "implicit", "domain": "family",
                  "need_type": "emotional"}).to_csv(er / "annotations_adjudicated.csv", index=False)
    pd.DataFrame({"post_id": list("abcd"), "arm": "culture", "post_length_words": 100}).to_csv(study.sample, index=False)
    (er / "merges.json").write_text(json.dumps({"tampo": "sama_ng_loob"}))
    preds = pd.DataFrame({"post_id": ["a", "c", "x"], "emotion": ["Tampo", "not_a_label", "hiya"],
                          "cultural_concept": ["none", "none", "hiya"]})
    scored = score_frame(preds, "mine", study).set_index("post_id")
    assert list(scored.index) == ["a", "c", "d"]                           # excluded "b" and unknown "x" dropped
    assert scored.loc["a", "pred"] == "sama_ng_loob" and scored.loc["a", "correct"] == 1   # merge applied
    assert scored.loc["c", "pred"] == "(invalid)" and scored.loc["c", "correct"] == 0     # out of schema
    assert scored.loc["d", "pred"] == "(invalid)" and not scored.loc["d", "valid"]        # missing = invalid
