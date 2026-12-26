"""Turn MindsDB SQL into plain fields and back, using MindsDB's own parser.

This is the heart of v2: because "is this answer right?" is something code can
check, we can filter training data and score models without guessing.
"""
import json
import re

from mindsdb_sql_parser import parse_sql

KINDS = {
    "CreateDatabase": "database",
    "CreateMLEngine": "ml_engine",
    "CreatePredictor": "model",
}


def _clean(text):
    return " ".join(str(text).split())


def _plain(params):
    """Bare words such as `engine = openai` parse as identifiers; MindsDB reads them
    as strings, so we do too. Raises TypeError on anything that is not a plain value."""
    params = {k: ".".join(v.parts) if hasattr(v, "parts") else v for k, v in (params or {}).items()}
    json.dumps(params)
    return params


def parse_fields(sql):
    """Return a dict describing the statement, or None if it is not valid SQL
    of one of the three kinds we train on."""
    try:
        ast = parse_sql(sql)
    except Exception:  # the parser raises several unrelated exception types
        return None
    kind = KINDS.get(type(ast).__name__)
    try:
        return _fields(kind, ast)
    except TypeError:
        return None


def _fields(kind, ast):
    if kind == "database":
        if not ast.engine:
            return None
        return {"kind": kind, "name": _clean(ast.name), "engine": ast.engine.lower(),
                "params": _plain(ast.parameters)}
    if kind == "ml_engine":
        return {"kind": kind, "name": _clean(ast.name), "engine": str(ast.handler).lower(),
                "params": _plain(ast.params)}
    if kind == "model":
        # Keep the simple form only: FROM / ORDER BY / WINDOW models are a good next step.
        if any(getattr(ast, f, None) for f in
               ("query_str", "order_by", "group_by", "window", "horizon")):
            return None
        if not ast.targets or len(ast.targets) != 1:
            return None
        params = _plain({k: v for k, v in (ast.using or {}).items() if not k.startswith("_")})
        return {"kind": kind, "name": _clean(ast.name), "target": _clean(ast.targets[0]),
                "engine": str(params.pop("engine", "")).lower(), "params": params}
    return None


def is_valid(sql):
    """True if MindsDB would accept the syntax (any statement type)."""
    try:
        return parse_sql(sql) is not None
    except Exception:
        return False


def _loose(v):
    if isinstance(v, dict):
        return {k: _loose(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_loose(x) for x in v]
    return v if isinstance(v, str) else json.dumps(v)


def same(a, b):
    """Do two field dicts mean the same thing? Layout and setting order are ignored, and
    5432 equals "5432", because the question does not say which one is wanted."""
    return a is not None and b is not None and _loose(a) == _loose(b)


def _using_value(v):
    if isinstance(v, str):
        return "'" + v.replace("'", "''") + "'"
    return json.dumps(v)


def render_sql(f):
    """Write the fields back out as SQL in one consistent style."""
    if f["kind"] == "database":
        sql = f"CREATE DATABASE {f['name']}\nWITH ENGINE = '{f['engine']}'"
        if f["params"]:
            sql += ",\nPARAMETERS = " + json.dumps(f["params"], indent=4)
        return sql + ";"
    using = [f"    {k} = {_using_value(v)}" for k, v in f["params"].items()]
    if f["kind"] == "ml_engine":
        sql = f"CREATE ML_ENGINE {f['name']}\nFROM {f['engine']}"
    else:
        sql = f"CREATE MODEL {f['name']}\nPREDICT {f['target']}"
        if f["engine"]:
            using.insert(0, f"    engine = '{f['engine']}'")
    if using:
        sql += "\nUSING\n" + ",\n".join(using)
    return sql + ";"


def extract_sql(answer):
    """Pull the SQL out of a model's reply (they often add ``` fences)."""
    m = re.search(r"```(?:\w+)?\s*\n(.*?)```", answer, re.S)
    return (m.group(1) if m else answer).strip()
