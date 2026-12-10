"""Turn 2WikiMultiHopQA (distractor split) into shell-agent tasks.

Each question becomes one self-contained KB slice:

    kb_episodes/<qid>/
      index.json               # {"titles": {title: "passages/<slug>.txt"}}
      passages/<slug>.txt      # the 10 paragraphs shipped with the question

The index exposes titles only, never which paragraph is supporting, so the policy
has to grep the title and then discover the second-hop entity from the first
paragraph it reads. That is the only thing this layout preserves from the original
multi-hop structure; everything else is plain file reading.

Usage:
    python3 gen_2wiki_kb.py --data /path/to/dev.json --out out/2wiki --sample 400
    python3 gen_2wiki_kb.py --data dev.json --out out/2wiki --sample 400 --heldout 100
"""

from __future__ import annotations

import argparse
import json
import random
import re
import shutil
from pathlib import Path
from typing import Any

TOOL_SYSTEM = """You are a research assistant. The knowledge base is at ./{kb_name}/:
- {kb_name}/index.json maps article titles to files under {kb_name}/passages/
- each passage file contains one article, several sentences per line

Read the index first, then open only the passages you need (cat, grep). Do not guess.
The last line must be exactly: #### <answer>"""

GOLD_SYSTEM = """You are a research assistant. The supporting passages are given below; do not read any files.
The last line must be exactly: #### <answer>"""

NO_TOOL_SYSTEM = """You are a research assistant. Answer from the question alone.
The last line must be exactly: #### <answer>"""

VARIANTS = ("no_tool", "tool", "gold")


def _slug(title: str) -> str:
    slug = re.sub(r"[^0-9A-Za-z]+", "_", title).strip("_").lower()
    return (slug or "untitled")[:80]


def _load(data_path: Path) -> list[dict[str, Any]]:
    text = data_path.read_text(encoding="utf-8")
    if text.lstrip().startswith("["):
        return json.loads(text)
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def _paragraphs(record: dict[str, Any]) -> dict[str, str]:
    return {title: " ".join(sentences) for title, sentences in record["context"]}


def _write_episode(dest: Path, paragraphs: dict[str, str]) -> dict[str, str]:
    """Write passages + index and return the title -> relative path map."""
    if dest.exists():
        shutil.rmtree(dest)
    (dest / "passages").mkdir(parents=True)
    mapping: dict[str, str] = {}
    used: set[str] = set()
    for title, text in paragraphs.items():
        slug = _slug(title)
        while slug in used:
            slug = f"{slug}_x"
        used.add(slug)
        relative = f"passages/{slug}.txt"
        (dest / relative).write_text(f"{title}\n{text}\n", encoding="utf-8")
        mapping[title] = relative
    (dest / "index.json").write_text(
        json.dumps({"titles": mapping}, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return mapping


def _build_row(
    record: dict[str, Any],
    variant: str,
    mapping: dict[str, str],
    paragraphs: dict[str, str],
) -> dict[str, Any]:
    qid = str(record["_id"])
    kb_name = f"kb_{qid}"
    supporting = [title for title, _ in record["supporting_facts"]]
    supporting = list(dict.fromkeys(supporting))
    required = [mapping[title] for title in supporting if title in mapping]
    gold_context = "\n\n".join(f"[{title}]\n{paragraphs[title]}" for title in supporting if title in paragraphs)

    if variant == "tool":
        system = TOOL_SYSTEM.format(kb_name=kb_name)
        user = record["question"]
    elif variant == "gold":
        system = GOLD_SYSTEM
        user = f"{record['question']}\n\nSupporting passages:\n{gold_context}"
    else:
        system = NO_TOOL_SYSTEM
        user = record["question"]

    prompt = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    metadata = {
        "qid": qid,
        "level": record.get("type", "bridge"),
        "variant": variant,
        "ground_truth": str(record["answer"]),
        "answer_type": "em",
        "evidence_keys": supporting,
        "required_files": required,
        "kb_root": kb_name,
        "kb_subdir": f"kb_episodes/{qid}",
    }
    return {
        "data_source": "2wiki",
        "prompt": prompt,
        "ability": "multi_hop_qa",
        "extra_info": {
            "qid": qid,
            "level": record.get("type", "bridge"),
            "question": record["question"],
            "answer": str(record["answer"]),
            "answer_type": "em",
            "evidence_keys": supporting,
            "required_files": required,
            "gold_context": gold_context,
            "tools_kwargs": {
                "task": {
                    "name": "finance_kb",
                    "sandbox": {"provider": "local"},
                    "prompt": prompt,
                    "metadata": metadata,
                }
            },
        },
    }


def _write_parquet(rows: list[dict[str, Any]], path: Path) -> None:
    import pandas as pd

    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(path, index=False)
    print(f"wrote {len(rows):4d} rows -> {path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="2Wiki dev/train json or jsonl (distractor split)")
    parser.add_argument("--out", default="out/2wiki")
    parser.add_argument("--sample", type=int, default=400, help="questions kept for the candidate pool")
    parser.add_argument("--heldout", type=int, default=100, help="questions locked away for final eval only")
    parser.add_argument("--min-paragraphs", type=int, default=10)
    parser.add_argument(
        "--types",
        default="compositional,inference",
        help="Comma-separated 2Wiki question types. 'comparison' needs parallel lookups and is excluded by default.",
    )
    parser.add_argument("--seed", type=int, default=20261115)
    args = parser.parse_args()

    records = _load(Path(args.data))
    rng = random.Random(args.seed)
    rng.shuffle(records)
    wanted = {name.strip() for name in args.types.split(",") if name.strip()}

    kept: list[dict[str, Any]] = []
    for record in records:
        if record.get("type") not in wanted:
            continue
        if len(record.get("context", [])) < args.min_paragraphs:
            continue
        titles = {title for title, _ in record.get("supporting_facts", [])}
        if len(titles) != 2:
            continue
        if not titles.issubset({title for title, _ in record["context"]}):
            continue
        kept.append(record)
        if len(kept) >= args.sample:
            break

    if not kept:
        raise SystemExit("no bridge questions passed the filters; check --data")

    out = Path(args.out)
    episodes = out / "kb_episodes"
    prepared: dict[str, tuple[dict[str, str], dict[str, str]]] = {}
    record_by_id = {str(record["_id"]): record for record in kept}
    for qid, record in record_by_id.items():
        paragraphs = _paragraphs(record)
        mapping = _write_episode(episodes / qid, paragraphs)
        prepared[qid] = (paragraphs, mapping)

    heldout_ids = [str(record["_id"]) for record in kept[: args.heldout]]
    pool_ids = [str(record["_id"]) for record in kept[args.heldout :]]

    for variant in VARIANTS:
        by_id = {
            qid: _build_row(record_by_id[qid], variant, prepared[qid][1], prepared[qid][0])
            for qid in prepared
        }
        _write_parquet([by_id[qid] for qid in heldout_ids], out / "qa" / variant / "heldout.parquet")
        _write_parquet([by_id[qid] for qid in pool_ids], out / "qa" / variant / "pool.parquet")

    manifest = {
        "source": str(Path(args.data).name),
        "seed": args.seed,
        "types": sorted(wanted),
        "questions": len(kept),
        "pool": len(pool_ids),
        "heldout": len(heldout_ids),
        "paragraphs_per_question": args.min_paragraphs,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {len(kept)} episodes -> {episodes}")
    print(json.dumps(manifest, ensure_ascii=False))


if __name__ == "__main__":
    main()
