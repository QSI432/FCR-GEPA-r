"""Prepare pinned EduardoRL problem pairs and read disjoint JSONL datasets."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from random import Random

DATASET = "dmacjam/eduardoRL-transfer-dataset"
REVISION = "5d7529f06359f31b692c92634f5cc11c8b7953af"


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as fp:
        rows = [json.loads(line) for line in fp if line.strip()]
    if not rows:
        raise ValueError(f"No records in {path}")
    ids = [str(r["id"]) for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError(f"Duplicate IDs in {path}")
    return rows


def dumps(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False)


def save(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(dumps(obj) + "\n", encoding="utf-8")
    temporary.replace(path)


def save_lines(path, records):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as out:
        for obj in records:
            out.write(dumps(obj) + "\n")
    temporary.replace(path)


def sources(rows):
    return {
        " ".join(r[k].split()).casefold()
        for r in rows
        for k in ("problem", "transfer_problem")
    }


def load_pairs(path):
    rows = read_jsonl(path)
    for r in rows:
        for key in ("problem", "answer", "transfer_problem", "transfer_answer"):
            if not isinstance(r.get(key), str) or not r[key].strip():
                raise ValueError(f"{r['id']} is missing {key}")
        if r.get("pre") is not None and not 0 <= r["pre"] <= 1:
            raise ValueError(f"{r['id']} has an invalid transfer pre-score")
    return rows


def prepare(output, manifest=None):
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    pools = {}
    for split in ("train", "test"):
        path = hf_hub_download(
            DATASET,
            f"data/{split}-00000-of-00001.parquet",
            repo_type="dataset",
            revision=REVISION,
        )
        pairs = []
        for i, record in enumerate(pq.read_table(path).to_pylist()):
            fields = {
                k: record[k]
                for k in ("problem", "answer", "transfer_problem", "transfer_answer")
            }
            if not all(isinstance(v, str) and v.strip() for v in fields.values()):
                continue
            pairs.append(
                {
                    **fields,
                    "id": f"{split}:{i}",
                    "pre": record["pre_solve_rate_transfer_problem"],
                }
            )
        pools[split] = pairs
    if manifest:
        requested = json.loads(Path(manifest).read_text(encoding="utf-8"))
        split_rows = {}
        for name in ("train", "validation", "test"):
            source = pools["test" if name == "test" else "train"]
            by_id = {r["id"]: r for r in source}
            split_rows[name] = [by_id[k] for k in requested[name]]
    else:
        # Keep the official test fold intact and group repeated question text before splitting.
        held_out = sources(pools["test"])
        selected = []
        shuffled = pools["train"].copy()
        Random(0).shuffle(shuffled)
        for row in shuffled:
            texts = sources([row])
            if len(texts) == 2 and texts.isdisjoint(held_out):
                selected.append(row)
                held_out.update(texts)
                if len(selected) == 8671:
                    break
        if len(selected) != 8671 or len(pools["test"]) != 494:
            raise ValueError("Unexpected number of eligible pairs at pinned source")
        split_rows = {
            "validation": selected[:160],
            "train": selected[160:],
            "test": pools["test"],
        }
    seen = set()
    for name, rows in split_rows.items():
        texts = sources(rows)
        if (
            not rows
            or len({r["id"] for r in rows}) != len(rows)
            or seen.intersection(texts)
        ):
            raise ValueError(f"Empty, duplicated or overlapping split: {name}")
        seen.update(texts)
    output = Path(output)
    for name, rows in split_rows.items():
        save_lines(output / f"{name}.jsonl", rows)
    save(
        output / "splits.json",
        {n: [r["id"] for r in rows] for n, rows in split_rows.items()},
    )
    print({n: len(rows) for n, rows in split_rows.items()})


def fingerprint(path):
    return sha256(Path(path).read_bytes()).hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("data/eduardo"))
    parser.add_argument("--manifest", type=Path)
    args = parser.parse_args()
    prepare(args.output, args.manifest)
