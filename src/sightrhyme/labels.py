"""Loading, validating and summarizing TPIPS odd-one-out labels.

Each line of a TPIPS split file is one triplet of images plus a list of named
"factors" (aspects). For each factor, annotators picked the odd one out; `probs`
is the share of votes each image received.

Design choices (see configs/attributes.json and the report's Data section):
- Factor names are free text with inconsistent case ("Camera distance" vs
  "camera distance"), so we normalize them before matching.
- Items whose votes are all zero (label "uncertain") carry no information and
  are dropped.
- The loader fails loudly on anything unexpected. A silent skip here would
  change every downstream number without anyone noticing.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

PATH_PATTERN = re.compile(r"data/odd_one_out/images/(\d+)_([012])\.png")
VALID_LABELS = {"p0", "p1", "p2", "uncertain"}
TOLERANCE = 1e-6


def normalize_name(name: str) -> str:
    """Lowercase, trim, and collapse internal whitespace: ' Camera  Distance ' -> 'camera distance'."""
    return re.sub(r"\s+", " ", name.strip().lower())


@dataclass(frozen=True)
class Triplet:
    """One triplet. `factors` maps normalized factor name -> vote shares (p0, p1, p2)."""

    triplet_id: str
    image_paths: tuple[str, str, str]
    factors: dict[str, tuple[float, float, float]] = field(hash=False)
    n_uncertain: int = 0  # factors dropped because nobody could tell


def _parse_line(line: str, where: str) -> Triplet:
    try:
        record = json.loads(line)
    except json.JSONDecodeError as err:
        raise ValueError(f"{where}: invalid JSON ({err})") from err

    paths = []
    ids = set()
    for k in range(3):
        path = record.get(f"p{k}_path")
        match = PATH_PATTERN.fullmatch(path or "")
        if match is None or int(match.group(2)) != k:
            raise ValueError(f"{where}: unexpected p{k}_path {path!r}")
        ids.add(match.group(1))
        paths.append(path)
    if len(ids) != 1:
        raise ValueError(f"{where}: the three images belong to different triplets {sorted(ids)}")
    triplet_id = ids.pop()

    raw_factors = record.get("factors")
    if not raw_factors or normalize_name(raw_factors[0]["name"]) != "overall":
        raise ValueError(f"{where}: first factor must be 'overall'")

    factors: dict[str, tuple[float, float, float]] = {}
    n_uncertain = 0
    for factor in raw_factors:
        name = normalize_name(factor["name"])
        label = factor["label"]
        probs = tuple(float(x) for x in factor["probs"])
        if label not in VALID_LABELS:
            raise ValueError(f"{where}: unknown label {label!r} for {name!r}")
        if len(probs) != 3 or any(x < 0 for x in probs):
            raise ValueError(f"{where}: bad probs {probs} for {name!r}")
        total = sum(probs)
        if total == 0:
            # All-zero votes go with the 'uncertain' label; drop the item.
            if label != "uncertain":
                raise ValueError(f"{where}: zero votes but label {label!r} for {name!r}")
            n_uncertain += 1
            continue
        if abs(total - 1) > TOLERANCE:
            raise ValueError(f"{where}: probs sum to {total} for {name!r}")
        if label == "uncertain":
            raise ValueError(f"{where}: label 'uncertain' with non-zero votes for {name!r}")
        if name in factors:
            # Never observed in TPIPS; refuse rather than guess which copy to keep.
            raise ValueError(f"{where}: factor {name!r} appears twice after normalization")
        factors[name] = probs

    return Triplet(triplet_id, tuple(paths), factors, n_uncertain)


def load_split(path: str | Path) -> list[Triplet]:
    """Load and validate one TPIPS split file (e.g. train_split.jsonl)."""
    path = Path(path)
    triplets = []
    seen_ids = set()
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            triplet = _parse_line(line, f"{path.name}:{line_no}")
            if triplet.triplet_id in seen_ids:
                raise ValueError(f"{path.name}:{line_no}: duplicate triplet {triplet.triplet_id}")
            seen_ids.add(triplet.triplet_id)
            triplets.append(triplet)
    return triplets


def unique_majority(probs: tuple[float, float, float]) -> int | None:
    """Index of the image with strictly the most votes, or None when the top is tied."""
    top = max(probs)
    winners = [k for k, p in enumerate(probs) if abs(p - top) <= TOLERANCE]
    return winners[0] if len(winners) == 1 else None


def human_reference(probs: tuple[float, float, float]) -> float:
    """Expected agreement of one randomly drawn human vote: sum of squared vote shares.

    Scored with the same agreement metric as the models (the vote share of the
    predicted image). It needs no vote count, which TPIPS does not store, and it
    reproduces the 67.5% human consensus reported by TPIPS on its test set.
    It counts the drawn annotator's own vote, so it is slightly optimistic.
    """
    return sum(p * p for p in probs)


def oracle_agreement(probs: tuple[float, float, float]) -> float:
    """Best agreement any model could get on this item: the largest vote share."""
    return max(probs)


def vote_denominator(probs: tuple[float, float, float], max_denominator: int = 12) -> int:
    """Smallest vote count consistent with the shares (0.25 -> 4, 0.2 -> 5).

    This is a lower bound: a unanimous item (1, 0, 0) gives 1 whatever the real
    number of annotators was. Used only to describe the data, never as a weight.
    """
    for n in range(1, max_denominator + 1):
        if all(abs(p * n - round(p * n)) <= 1e-6 for p in probs):
            return n
    raise ValueError(f"vote shares {probs} are not multiples of 1/n for n <= {max_denominator}")


def load_attribute_map(path: str | Path) -> dict[str, list[str]]:
    """Read configs/attributes.json: attribute key -> accepted normalized factor names."""
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    mapping = config["attributes"]
    for key, names in mapping.items():
        bad = [n for n in names if normalize_name(n) != n]
        if bad:
            raise ValueError(f"attribute {key!r}: names must already be normalized, got {bad}")
    owners: dict[str, str] = {}
    for key, names in mapping.items():
        for name in names:
            if name in owners:
                raise ValueError(f"factor name {name!r} mapped to both {owners[name]!r} and {key!r}")
            owners[name] = key
    return mapping


def attribute_probs(triplet: Triplet, names: list[str]) -> tuple[float, float, float] | None:
    """Vote shares for the attribute, or None if the triplet has no factor with an accepted name."""
    found = [triplet.factors[n] for n in names if n in triplet.factors]
    if len(found) > 1:
        raise ValueError(f"triplet {triplet.triplet_id} matches the attribute through several names {names}")
    return found[0] if found else None
