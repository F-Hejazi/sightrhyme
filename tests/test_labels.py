"""Unit tests for sightrhyme.labels. Run with: python -m pytest -q"""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sightrhyme import labels  # noqa: E402


def make_line(factors, triplet="000123"):
    record = {f"p{k}_path": f"data/odd_one_out/images/{triplet}_{k}.png" for k in range(3)}
    record["factors"] = factors
    return json.dumps(record)


OVERALL = {"name": "overall", "label": "p1", "probs": [0.0, 1.0, 0.0]}


def write(tmp_path, *lines):
    path = tmp_path / "split.jsonl"
    path.write_text("\n".join(lines) + "\n")
    return path


def test_normalize_name():
    assert labels.normalize_name("  Camera   Distance ") == "camera distance"


def test_unique_majority_handles_ties():
    assert labels.unique_majority((0.2, 0.6, 0.2)) == 1
    assert labels.unique_majority((0.4, 0.2, 0.4)) is None
    assert labels.unique_majority((1 / 3, 1 / 3, 1 / 3)) is None


def test_reference_numbers():
    assert labels.human_reference((1.0, 0.0, 0.0)) == 1.0
    assert labels.human_reference((0.5, 0.5, 0.0)) == pytest.approx(0.5)
    assert labels.oracle_agreement((0.2, 0.6, 0.2)) == 0.6


def test_vote_denominator():
    assert labels.vote_denominator((0.25, 0.75, 0.0)) == 4
    assert labels.vote_denominator((0.2, 0.4, 0.4)) == 5
    assert labels.vote_denominator((1 / 3, 2 / 3, 0.0)) == 3
    assert labels.vote_denominator((1.0, 0.0, 0.0)) == 1


def test_load_normalizes_and_drops_uncertain(tmp_path):
    line = make_line([
        OVERALL,
        {"name": "Camera Distance", "label": "p0", "probs": [0.8, 0.2, 0.0]},
        {"name": "boat type", "label": "uncertain", "probs": [0.0, 0.0, 0.0]},
    ])
    [triplet] = labels.load_split(write(tmp_path, line))
    assert triplet.triplet_id == "000123"
    assert set(triplet.factors) == {"overall", "camera distance"}
    assert triplet.n_uncertain == 1


@pytest.mark.parametrize("bad_factor", [
    {"name": "x", "label": "p0", "probs": [0.5, 0.2, 0.2]},        # does not sum to 1
    {"name": "x", "label": "p0", "probs": [0.0, 0.0, 0.0]},        # zero votes but not 'uncertain'
    {"name": "x", "label": "uncertain", "probs": [1.0, 0.0, 0.0]},  # 'uncertain' with votes
    {"name": "x", "label": "p3", "probs": [1.0, 0.0, 0.0]},        # unknown label
    {"name": "Overall", "label": "p0", "probs": [1.0, 0.0, 0.0]},  # duplicate after normalization
])
def test_load_rejects_bad_factors(tmp_path, bad_factor):
    with pytest.raises(ValueError):
        labels.load_split(write(tmp_path, make_line([OVERALL, bad_factor])))


def test_load_rejects_mismatched_paths_and_duplicates(tmp_path):
    record = json.loads(make_line([OVERALL]))
    record["p2_path"] = "data/odd_one_out/images/999999_2.png"
    with pytest.raises(ValueError):
        labels.load_split(write(tmp_path, json.dumps(record)))
    with pytest.raises(ValueError):
        labels.load_split(write(tmp_path, make_line([OVERALL]), make_line([OVERALL])))


def test_attribute_map_rejects_overlaps(tmp_path):
    config = {"attributes": {"a": ["camera distance"], "b": ["camera distance"]}}
    path = tmp_path / "attributes.json"
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError):
        labels.load_attribute_map(path)
