"""Build train/val/test sets from the MindsDB docs. No LLM and no API key needed.

    python build_dataset.py --docs path/to/mindsdb/docs --out data
"""
import argparse
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

from sql_utils import parse_fields, render_sql, same

SQL_BLOCK = re.compile(r"^[ \t]*```sql[^\n]*\n(.*?)^[ \t]*```", re.S | re.M)

TEMPLATES = {
    "database": [
        "Connect MindsDB to {engine} and call the connection {name}.{params}",
        "Create a {engine} data source named {name}.{params}",
        "I want to query my {engine} data from MindsDB. Name it {name}.{params}",
        "Write the SQL that adds a database {name} using the {engine} engine.{params}",
    ],
    "ml_engine": [
        "Create an ML engine named {name} from the {engine} handler.{params}",
        "Set up {engine} as an ML engine called {name}.{params}",
        "Register the {engine} integration in MindsDB under the name {name}.{params}",
    ],
    "model": [
        "Create a model {name} that predicts {target}{with_engine}.{params}",
        "I need a MindsDB model called {name}. The output column is {target}{with_engine}.{params}",
        "Write the SQL for a model named {name} predicting {target}{with_engine}.{params}",
    ],
}
# Val and test use wording that training never sees. Otherwise a good score could just
# mean "recognised the template".
HELD_OUT_TEMPLATES = {
    "database": ["We keep our data in {engine}. Hook it up as {name} please.{params}",
                 "How do I link {engine} so that I can refer to it as {name}?{params}"],
    "ml_engine": ["I'd like to use {engine} for AI models; the engine should be {name}.{params}"],
    "model": ["Build {name}, which should fill in the {target} column{with_engine}.{params}",
              "How do I get MindsDB to generate {target}{with_engine}? Call it {name}.{params}"],
}
NAMES = {
    "database": ["sales_db", "prod_data", "my_source", "analytics_conn", "team_db", "warehouse_1"],
    "ml_engine": ["my_engine", "llm_engine", "prod_engine", "team_engine"],
    "model": ["review_model", "my_predictor", "support_bot", "forecast_v2", "text_helper"],
}


def statements(text):
    """Yield individual SQL statements from the ```sql blocks of one page."""
    for block in SQL_BLOCK.findall(text):
        block = re.sub(r"\s--- .*$", "", block, flags=re.M)  # docs-only side notes
        for part in re.split(r";[ \t]*(?:\n|$)", block):
            if part.strip():
                yield part.strip() + ";"


def make_prompt(f, template, held_out=False):
    """Every value in the answer must appear in the question. If it does not,
    we would be training the model to make things up."""
    params = ""
    if f["params"]:
        pairs = [(k, v if isinstance(v, str) else json.dumps(v)) for k, v in f["params"].items()]
        params = ("\nUse these values:\n" + "\n".join(f"- {k}: {v}" for k, v in pairs) if held_out
                  else " Settings: " + "; ".join(f"{k} is {v}" for k, v in pairs) + ".")
    return template.format(name=f["name"], engine=f["engine"], target=f.get("target"), params=params,
                           with_engine=f" using the engine {f['engine']}" if f["engine"] else "")


def split_of(group):
    """Stable split. Whole groups go to one side, so test engines/pages are unseen."""
    n = int(hashlib.sha256(group.encode()).hexdigest(), 16) % 100
    return "test" if n < 30 else "val" if n < 40 else "train"


def collect(docs):
    seen, items, stats = set(), [], Counter()
    for path in sorted(p for p in docs.rglob("*") if p.suffix in (".md", ".mdx")):
        for sql in statements(path.read_text(encoding="utf-8")):
            stats["statements"] += 1
            f = parse_fields(sql)
            if f is None:
                stats["skipped: other kind, or not valid"] += 1
                continue
            if not same(f, parse_fields(render_sql(f))):
                stats["skipped: did not survive a round trip"] += 1
                continue
            key = json.dumps({k: v for k, v in f.items() if k != "name"}, sort_keys=True)
            if key in seen:
                stats["skipped: duplicate"] += 1
                continue
            seen.add(key)
            page = path.relative_to(docs).as_posix()
            group = page if f["kind"] == "model" else f["engine"].replace("_", "")
            items.append({"fields": f, "source": page, "split": split_of(f"{f['kind']}:{group}")})
            stats[f"kept: {f['kind']}"] += 1
    return items, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("data"))
    ap.add_argument("--variants", type=int, default=4, help="phrasings per training statement")
    args = ap.parse_args()

    items, stats = collect(args.docs)
    if not items:
        raise SystemExit(f"No usable SQL found under {args.docs}. Newer MindsDB releases dropped "
                         "the .mdx docs; check out tag v25.3.1.0 (see README).")
    rng = random.Random(0)
    rows = {"train": [], "val": [], "test": []}
    for it in items:
        f, split = it["fields"], it["split"]
        train = split == "train"
        templates = (TEMPLATES if train else HELD_OUT_TEMPLATES)[f["kind"]]
        for i in range(args.variants if train else 1):
            g = dict(f)
            if i:  # rename copies, so the model learns to read the name and not memorise it
                g["name"] = rng.choice(NAMES[f["kind"]])
            template = templates[i % len(templates)] if train else rng.choice(templates)
            rows[split].append({"prompt": make_prompt(g, template, held_out=not train),
                                "sql": render_sql(g), "kind": f["kind"], "source": it["source"]})
    args.out.mkdir(parents=True, exist_ok=True)
    for split, data in rows.items():
        rng.shuffle(data)
        with open(args.out / f"{split}.jsonl", "w", encoding="utf-8") as fh:
            fh.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in data)
    for k, v in sorted(stats.items()):
        print(f"{v:5d}  {k}")
    print({k: len(v) for k, v in rows.items()})


if __name__ == "__main__":
    main()
