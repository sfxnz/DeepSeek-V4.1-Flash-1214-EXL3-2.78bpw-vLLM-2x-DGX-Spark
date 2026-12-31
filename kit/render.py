# vendored from sfxnz/forge kit @ 3d294ff
# Regenerate the marked blocks of run.sh and README.md from recipe.yaml.
#
#   python3 kit/render.py            rewrite the generated blocks in place
#   python3 kit/render.py --check    exit 1 with a unified diff if any block is stale
#   python3 kit/render.py --strict   accepted for compatibility. Evidence is always required
#
# recipe.yaml is the source of truth. Nothing outside these markers is touched:
#   run.sh     # BEGIN generated from recipe.yaml - edit recipe.yaml and run kit/render.py
#              # END generated
#   README.md  <!-- BEGIN generated defaults from recipe.yaml - edit recipe.yaml and run kit/render.py -->
#              <!-- END generated defaults -->
#              <!-- BEGIN generated measured from recipe.yaml - edit recipe.yaml and run kit/render.py -->
#              <!-- END generated measured -->
#
# Inside the run.sh block every NAME="${NAME:-value}" line takes its value from serve.env; comment and
# derived lines are kept verbatim. serve.env must list exactly those names, in run.sh order. README
# defaults rows may use {NAME} placeholders for serve.env values. Needs python3 and PyYAML.
import argparse
import difflib
import json
import math
import re
import sys
from pathlib import Path

import yaml

RUN_BEGIN = "# BEGIN generated from recipe.yaml - edit recipe.yaml and run kit/render.py"
RUN_END = "# END generated"
DEFAULT_LINE = re.compile(r'^([A-Z][A-Z0-9_]*)="\$\{\1:-.*\}"$')
PLACEHOLDER = re.compile(r"\{([A-Z][A-Z0-9_]*)\}")
DEFAULTS_HEADER = ["| Setting | Value |", "|---|---|"]
MEASURED_HEADER = [
    "| Phase | Concurrency | Decode tok/s (mean per stream) | Aggregate tok/s | TTFT p50 |",
    "|---|---|---:|---:|---:|",
]


def md_markers(name):
    return (
        f"<!-- BEGIN generated {name} from recipe.yaml - edit recipe.yaml and run kit/render.py -->",
        f"<!-- END generated {name} -->",
    )


def find_block(lines, begin, end, path):
    """Return (start, stop) so that lines[start:stop] is the body between the marker lines."""
    starts = [i for i, line in enumerate(lines) if line == begin]
    if len(starts) != 1:
        sys.exit(f"render: {path}: need exactly one `{begin}` line, found {len(starts)}")
    try:
        stop = lines.index(end, starts[0] + 1)
    except ValueError:
        sys.exit(f"render: {path}: `{begin}` has no `{end}`")
    return starts[0] + 1, stop


def render_run_sh(text, env):
    lines = text.split("\n")
    start, stop = find_block(lines, RUN_BEGIN, RUN_END, "run.sh")
    body, seen = [], []
    for line in lines[start:stop]:
        m = DEFAULT_LINE.match(line)
        if not m:
            body.append(line)
            continue
        name = m.group(1)
        if name not in env:
            sys.exit(f"render: run.sh sets {name} inside the generated block but serve.env has no {name}")
        seen.append(name)
        body.append(f'{name}="${{{name}:-{env[name]}}}"')
    if seen != list(env):
        sys.exit(
            "render: serve.env must list the generated run.sh defaults in run.sh order\n"
            f"  run.sh:      {' '.join(seen)}\n  recipe.yaml: {' '.join(env)}"
        )
    return "\n".join(lines[:start] + body + lines[stop:])


def fill(template, env):
    def value(m):
        name = m.group(1)
        if name not in env:
            sys.exit(f"render: README row uses {{{name}}} but serve.env has no {name}")
        return env[name]

    return PLACEHOLDER.sub(value, template)


def render_readme(text, recipe):
    env = recipe["serve"]["env"]
    lines = text.split("\n")
    start, stop = find_block(lines, *md_markers("defaults"), "README.md")
    rows = [f"| {fill(k, env)} | {fill(v, env)} |" for row in recipe["readme"]["defaults"] for k, v in row.items()]
    lines[start:stop] = DEFAULTS_HEADER + rows
    start, stop = find_block(lines, *md_markers("measured"), "README.md")
    raw_rows = recipe["measured"]["decode"].get("rows") or []
    if raw_rows:
        rows = [
            f"| {r['phase']} | {r['concurrency']} | {r['decode']} | {r['aggregate']} | {r['ttft_p50']} s |"
            for r in raw_rows
        ]
        lines[start:stop] = MEASURED_HEADER + rows
    else:
        lines[start:stop] = [
            "> Public decode numbers for this recipe are gated on **Non-Greedy Prose (`T = 0.7-1.0`, Thinking On)** with verified protocol metadata and are pending re-measurement."
        ]
    return "\n".join(lines)


def _unique_fields(items):
    record = dict(items)
    if len(record) != len(items):
        raise ValueError("duplicate decode evidence field")
    return record


def check_decode(recipe, repo):
    """Show only matched, successful, non-greedy prose with thinking enabled."""
    seen = set()
    for row in recipe["measured"]["decode"].get("rows") or []:
        file = (repo / row["evidence"]).resolve()
        if not file.is_relative_to(repo.resolve()) or not file.is_file():
            raise ValueError("expected local decode evidence")
        raw = json.loads(file.read_text(), object_pairs_hook=_unique_fields)
        if not isinstance(raw, dict):
            raise ValueError("expected a decode object")
        budget = raw.get("max_tokens")
        if (type(budget) is not int or budget < 1 or row.get("max_tokens") != str(budget)
                or type(raw.get("fill_to_max")) is not bool
                or row.get("fill_to_max") != str(raw["fill_to_max"]).lower()):
            raise ValueError("missing or mismatched output budget or fill policy")
        n = int(row["concurrency"])
        temperature = raw["temperature"]
        if (raw["bench_id"] != "llm-decode" or raw["status"] != "succeeded"
                or not isinstance(raw["run_id"], str) or not raw["run_id"].strip()
                or row["run_id"] != raw["run_id"]
                or raw["model"] != "deepseek-ai/DeepSeek-V4.1-Flash-1214"
                or row["phase"] != "prose" or raw["domain"] != "prose" or row["domain"] != "prose"
                or type(temperature) not in (int, float) or not 0.7 <= temperature <= 1.0
                or temperature != float(row["temperature"]) or raw["thinking"] is not True
                or row["thinking"] != "true" or n <= 0 or n in seen):
            raise ValueError("invalid or repeated decode protocol")
        if "effective_temperature" in raw:
            effective = raw["effective_temperature"]
            if type(effective) not in (int, float) or not 0.7 <= effective <= 1.0:
                raise ValueError("effective temperature outside sampled prose")
        if not isinstance(raw["levels"], list) or any(not isinstance(x, dict) for x in raw["levels"]):
            raise ValueError("invalid concurrency levels")
        seen.add(n)
        level, = (x for x in raw["levels"] if x["level"] == n)
        counts = ("level", "streams_ok", "streams_total", "completion_tokens")
        if (any(type(level.get(k)) is not int for k in counts)
                or level["streams_ok"] != n or level["streams_total"] != n
                or level["completion_tokens"] > n * budget
                or any(type(level.get(k)) not in (int, float) for k in ("ttft_ms", "stream_tok_s", "aggregate_tok_s"))
                or level["completion_tokens_source"] != "usage" or level["completion_tokens"] <= n):
            raise ValueError("incomplete streams or unverified usage")
        for key, number in (("decode", level["stream_tok_s"]), ("aggregate", level["aggregate_tok_s"]),
                            ("ttft_p50", level["ttft_ms"] / 1000)):
            if not math.isfinite(number) or number <= 0 or not math.isclose(float(row[key]), number, rel_tol=0, abs_tol=1e-12):
                raise ValueError(f"mismatched {key} for concurrency {n}")


def main():
    ap = argparse.ArgumentParser(description="Regenerate run.sh and README.md blocks from recipe.yaml.")
    ap.add_argument("--check", action="store_true", help="print a diff and exit 1 instead of writing")
    ap.add_argument("--strict", action="store_true", help="retained for compatibility, evidence is always checked")
    args = ap.parse_args()
    repo = Path(__file__).resolve().parent.parent
    recipe = yaml.load((repo / "recipe.yaml").read_text(), Loader=yaml.BaseLoader)
    try:
        check_decode(recipe, repo)
    except (KeyError, TypeError, ValueError, OSError, OverflowError) as exc:
        sys.exit(f"render: invalid decode evidence ({exc})")
    renderers = {
        "run.sh": lambda text: render_run_sh(text, recipe["serve"]["env"]),
        "README.md": lambda text: render_readme(text, recipe),
    }
    stale = False
    for name, render in renderers.items():
        old = (repo / name).read_text()
        new = render(old)
        if new == old:
            continue
        if args.check:
            sys.stdout.writelines(difflib.unified_diff(old.splitlines(True), new.splitlines(True), f"a/{name}", f"b/{name}"))
            stale = True
        else:
            (repo / name).write_text(new)
            print(f"render: wrote {name}")
    if stale:
        sys.exit("render: generated blocks are stale. Run: python3 kit/render.py")


if __name__ == "__main__":
    main()
