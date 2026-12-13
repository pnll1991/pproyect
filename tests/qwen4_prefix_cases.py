"""Create two distinct questions about the same document at 120k and 500k.

Run with a local Qwen4 tokenizer and a scratch directory. For example,
python3 tests/qwen4_prefix_cases.py TOKENIZER DIR
Add --check 500000b RESPONSE.json to verify HTTP output. Repeat --check
with the same tag to compare the complete texts of cold and cached requests.
For a native regression feed cold.req and reuse.req to separate --mode serve
runs. Save combined stdout and stderr and pass --native COLD_LOG REUSE_LOG.
For a 1024-row engine with three checkpoints, also run ring.req and pass
--ring RING_LOG to check truncation, edits and recovery of the original IDs.
Use resume.req and --resume RESUME_LOG to check long extensions from odd
checkpoint indices on a 1024-row engine.
Run history.req once without the cache and once with four earlier checkpoints.
Compare both logs with --history COLD_LOG CACHED_LOG.
"""

import argparse
from bisect import bisect_right
import hashlib
import json
from pathlib import Path
import re

from transformers import AutoTokenizer

from qwen4_500k import IDS_SHA256, MARKERS, ORDER, request


EXPECTED = dict(MARKERS.values())
ORDERS = {"a": ORDER, "b": ORDER[::-1]}
LIMITS = {120000: 256, 500000: 1024}
SEQUENCES = {"cold": "ab", "reuse": "aaba"}
# Edit the end first, then move further back without undoing the first edit.
EDITS = {"LUNA": "39724054", "ROBLE": "42317324"}
HISTORY = ("a", *EDITS)

# The two short outputs are probes. Compare all subsequent complete answers
# with the uncached reference, including the first ID after each restore.
RING_CASES = (("500000a", 0), ("trim", 498688), ("500000a", 498688),
              ("edit", 497664), ("500000b", 497664), ("500000a", 499712))

# Prompt length, generation limit and expected cache hit. An unrelated
# four-token prompt invalidates checkpoints between trials.
RESUME_CASES = ((4, 5, 0), (12287, 24, 0),
                (4, 5, 0), (1025, 8, 0), (12287, 24, 1024),
                (4, 5, 0), (3073, 8, 0), (12287, 24, 3072))


def short_document(content):
    """Keep 3,673 complete orders and scale each marker's position to 120k."""
    header, *lines, question = content.splitlines()
    rows = [line for line in lines if line.startswith("pedido=")][:3673]
    for n, (name, folio) in reversed(MARKERS.items()):
        rows.insert(n * 120000 // 500000, f"=== ACTA DE CONTROL | {name} | FOLIO {folio} ===")
    question = question.split(" A continuación,")[0]
    question += " No agregues nada más. La respuesta debe contener exactamente doce líneas."
    return "\n".join([header, *rows, "", question])


def write_case(tok, out, body, size, variant, expected=EXPECTED):
    tag = f"{size}{variant}"
    prompt = tok.apply_chat_template(
        body["messages"], tokenize=False, enable_thinking=False, reasoning_effort="off",
        preserve_thinking=False, add_generation_prompt=True,
    )
    encoded = tok(prompt, add_special_tokens=False, return_offsets_mapping=True)
    ids = encoded["input_ids"]
    csv = ",".join(map(str, ids))
    digest = hashlib.sha256(csv.encode()).hexdigest()
    if len(ids) != size or (tag == "500000a" and digest != IDS_SHA256):
        raise ValueError(f"{tag} differs from the expected prompt ({len(ids)} tokens, {digest})")
    starts = [start for start, _ in encoded["offset_mapping"]]
    positions = {}
    for name, value in expected.items():
        if prompt.count(value) != 1:
            raise ValueError(f"{tag} must contain exactly one occurrence of {value}")
        positions[name] = bisect_right(starts, prompt.index(value)) - 1
    payload = json.dumps(body, ensure_ascii=False).encode()
    meta = dict(tag=tag, tokens=size, positions=positions, expected=expected,
                order=ORDERS.get(variant, ORDER), sha256=hashlib.sha256(payload).hexdigest(),
                bytes=len(payload), max_tokens=body["max_tokens"], ids_sha256=digest)
    (out / f"{tag}.payload").write_bytes(payload)
    (out / f"{tag}.ids").write_text(csv + "\n", encoding="ascii")
    (out / f"{tag}.metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="ascii")
    return ids


def generate(tok, out):
    out.mkdir(parents=True, exist_ok=True)
    body = request()
    original = body["messages"][0]["content"]
    for size, limit in LIMITS.items():
        content = original if size == 500000 else short_document(original)
        body["max_tokens"] = limit
        body["messages"][0]["content"] = content
        a = write_case(tok, out, body, size, "a")
        body["messages"][0]["content"] = content.replace(", ".join(ORDER), ", ".join(ORDERS["b"]))
        b = write_case(tok, out, body, size, "b")
        shared = next((i for i, pair in enumerate(zip(a, b)) if pair[0] != pair[1]), size)
        if not 0 < size - shared <= 150:
            raise ValueError(f"Unexpected common prefix of {shared} tokens for {size}")
        print(f"{size} tokens, {shared} shared, {size - shared} in the changed suffix")
        if size == 500000:
            write_ring(out, a, b)
        if size == 120000:
            write_resume(out, a)
        expected = EXPECTED.copy()
        previous = a
        for name, folio in EDITS.items():
            content = content.replace(expected[name], folio)
            body["messages"][0]["content"] = content
            expected[name] = folio
            edited = write_case(tok, out, body, size, name, expected)
            if sum(x != y for x, y in zip(previous, edited)) != 1:
                raise ValueError(f"{name} must change a single token")
            previous = edited
    for run, variants in {**SEQUENCES, "history": HISTORY}.items():
        with (out / f"{run}.req").open("w", encoding="ascii") as stream:
            for size, limit in LIMITS.items():
                for variant in variants:
                    ids = (out / f"{size}{variant}.ids").read_text(encoding="ascii").strip()
                    print(f"REQ {limit} {ids}", file=stream)
            print("QUIT", file=stream)


def write_resume(out, a):
    with (out / "resume.req").open("w", encoding="ascii") as stream:
        for length, limit, _ in RESUME_CASES:
            ids = [1, 2, 3, 4] if length == 4 else a[:length]
            print(f"REQ {limit} " + ",".join(map(str, ids)), file=stream)
        print("QUIT", file=stream)


def check_resume(path):
    log = path.read_text()
    outputs = re.findall(r"^OUT ([0-9,]+)$", log, re.M)
    metrics = re.findall(r"^\[SERVE\] prompt=(\d+) out=(\d+) .*?cached=(\d+) evaluated=(\d+)", log, re.M)
    if len(outputs) != len(RESUME_CASES) or len(metrics) != len(outputs) or re.search(r"^ERR ", log, re.M):
        raise ValueError("Missing or unexpected resume frames")
    reference = {}
    for (length, limit, hit), output, fields in zip(RESUME_CASES, outputs, metrics):
        ids = list(map(int, output.split(",")))
        if not 1 <= len(ids) <= limit or tuple(map(int, fields)) != (length, len(ids), hit, length - hit):
            raise ValueError(f"Incorrect counters for {length} tokens with {hit} cached")
        if reference.setdefault(length, ids) != ids:
            raise ValueError(f"Output IDs changed after restoring {hit} tokens")
    print("Extensions from 1024 and 3072 matched the cold output IDs")


def write_ring(out, a, b):
    with (out / "ring.req").open("w", encoding="ascii") as stream:
        for tag, _ in RING_CASES:
            ids = b if tag == "500000b" else a
            if tag == "trim":
                ids = a[:499712]
            elif tag == "edit":
                if a[498687] == 205:
                    raise ValueError("Edit must actually change the prompt")
                ids = a[:498687] + [205] + a[498688:]
            limit = 8 if tag in ("edit", "trim") else LIMITS[500000]
            print(f"REQ {limit} " + ",".join(map(str, ids)), file=stream)
        print("QUIT", file=stream)


def check_answer(tag, text):
    pairs = re.findall(r"(?m)^([A-Z]+)=(\d{8})\s*$", text)
    variant = tag.lstrip("0123456789")
    expected = EXPECTED.copy()
    if variant in EDITS:
        for key, value in EDITS.items():
            expected[key] = value
            if key == variant:
                break
    if pairs != [(name, expected[name]) for name in ORDERS.get(variant, ORDER)]:
        raise ValueError(f"{tag} returned missing, incorrect or out-of-order folios")


def check_history(tok, out, cold, cached):
    cases = [(size, v) for size in LIMITS for v in HISTORY]
    reference = {}
    for reuse, path in ((False, cold), (True, cached)):
        log = path.read_text()
        outputs = re.findall(r"^OUT ([0-9,]+)$", log, re.M)
        metrics = re.findall(r"^\[SERVE\] prompt=(\d+) out=(\d+) .*?cached=(\d+) evaluated=(\d+)", log, re.M)
        if len(outputs) != len(cases) or len(metrics) != len(cases) or re.search(r"^ERR ", log, re.M):
            raise ValueError(f"Missing or unexpected history frames in {path}")
        for (size, variant), output, fields in zip(cases, outputs, metrics):
            tag = f"{size}{variant}"
            ids = list(map(int, output.split(",")))
            length, count, hit, evaluated = map(int, fields)
            if length != size or count != len(ids) or not 0 < count <= LIMITS[size] or hit + evaluated != size:
                raise ValueError(f"Incorrect history counters for {tag}")
            if reuse and variant in EDITS:
                meta = json.loads((out / f"{tag}.metadata.json").read_bytes())
                if not 0 < hit <= meta["positions"][variant] or hit % 1024:
                    raise ValueError(f"Invalid restart at {hit} for {tag}")
            elif hit:
                raise ValueError(f"Expected cold input for {tag}")
            if reference.setdefault(tag, ids) != ids:
                raise ValueError(f"Output IDs changed after editing {tag}")
            check_answer(tag, tok.decode(ids, skip_special_tokens=True))
            print(f"{tag} matched {count} IDs and 12 folios with {hit} cached")


def check_native(tok, cold, reuse, ring=None):
    reference = {}
    for run, path in (("cold", cold), ("reuse", reuse), ("ring", ring)):
        if path is None:
            continue
        log = path.read_text()
        outputs = re.findall(r"^OUT ([0-9,]+)$", log, re.M)
        metrics = re.findall(r"^\[SERVE\] prompt=(\d+) out=(\d+) (.*)$", log, re.M)
        tags = ([tag for tag, _ in RING_CASES] if run == "ring" else
                [f"{size}{v}" for size in LIMITS for v in SEQUENCES[run]])
        if len(outputs) != len(tags) or len(metrics) != len(tags) or re.search(r"^ERR ", log, re.M):
            raise ValueError(f"Missing or unexpected frames in {path}")
        for i, (tag, output, (length, count, stats)) in enumerate(zip(tags, outputs, metrics)):
            ids = list(map(int, output.split(",")))
            expected_size = {"trim": 499712, "edit": 500000}.get(tag)
            if int(length) != (expected_size or int(tag[:-1])) or int(count) != len(ids):
                raise ValueError(f"Incorrect lengths for {tag}")
            hit = re.search(r"cached=(\d+) evaluated=(\d+)", stats)
            if run != "cold" and not hit:
                raise ValueError(f"Missing cache counters for {tag}")
            if hit:
                cached, evaluated = map(int, hit.groups())
                if run == "ring":
                    valid = cached == RING_CASES[i][1]
                else:
                    valid = (cached > 0) == (run == "reuse" and i % len(SEQUENCES[run]) != 0)
                if cached + evaluated != int(length) or not valid:
                    raise ValueError(f"Unexpected reuse for {tag} in {path}")
            if tag in ("edit", "trim"):
                if not 1 <= len(ids) <= 8:
                    raise ValueError(f"Unexpected probe length for {tag}")
                continue
            if reference.setdefault(tag, ids) != ids:
                raise ValueError(f"Output IDs changed for {tag} in {path}")
            check_answer(tag, tok.decode(ids, skip_special_tokens=True))
            print(f"{run} {tag} matched {len(ids)} IDs and 12 folios")


def check_responses(files):
    seen = {}
    for tag, path in files:
        if tag not in {f"{size}{v}" for size in LIMITS for v in (*ORDERS, *EDITS)}:
            raise ValueError(f"Unknown test case {tag}")
        response = json.loads(Path(path).read_bytes())
        usage = response["usage"]
        size = int(re.match(r"\d+", tag).group())
        if usage["prompt_tokens"] != size or not 0 < usage["completion_tokens"] <= LIMITS[size]:
            raise ValueError(f"Unexpected token counts for {tag} in {path}")
        text = response["choices"][0]["message"]["content"]
        check_answer(tag, text)
        if seen.setdefault(tag, text) != text:
            raise ValueError(f"{tag} output differs from the first response")
        print(f"{tag} matched 12/12 folios, text SHA-256 {hashlib.sha256(text.encode()).hexdigest()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--check", action="append", nargs=2, metavar=("TAG", "RESPONSE"))
    parser.add_argument("--native", nargs=2, type=Path, metavar=("COLD_LOG", "REUSE_LOG"))
    parser.add_argument("--ring", type=Path, metavar="RING_LOG")
    parser.add_argument("--resume", type=Path, metavar="RESUME_LOG")
    parser.add_argument("--history", nargs=2, type=Path, metavar=("COLD_LOG", "CACHED_LOG"))
    args = parser.parse_args()
    if args.ring and not args.native:
        parser.error("--ring requires --native")
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    generate(tokenizer, args.out)
    if args.native:
        check_native(tokenizer, *args.native, ring=args.ring)
    if args.resume:
        check_resume(args.resume)
    if args.history:
        check_history(tokenizer, args.out, *args.history)
    if args.check:
        check_responses(args.check)
