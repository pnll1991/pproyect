"""Recreate the 500k-token regression without loading any model weights.

Run with a local tokenizer directory and a scratch directory. Feed orders.ids to
the engine in hybrid-both mode with --max-new 1024. Pass the resulting log and
optionally HTTP response files here to check the exact sequences and retrieval.
"""

import argparse
import hashlib
import json
from pathlib import Path
import random
import re

from transformers import AutoTokenizer


# The keys are the numbers of the orders immediately following each marker.
MARKERS = {
    48: ("CIELO", "15010333"),
    996: ("SIERRA", "10897076"),
    2009: ("BRISA", "62485600"),
    3529: ("AMBAR", "29290184"),
    5372: ("PUMA", "30282395"),
    6522: ("NORTE", "87209014"),
    8048: ("OLMO", "90656680"),
    9577: ("ROBLE", "62317324"),
    11666: ("DELTA", "79901574"),
    12986: ("TRIGO", "13270296"),
    14431: ("LUNA", "79724054"),
    15278: ("CAUCE", "40260460"),
}
ORDER = "LUNA SIERRA ROBLE CAUCE NORTE AMBAR CIELO DELTA PUMA BRISA OLMO TRIGO".split()
IDS_SHA256 = "7371fc007565febbb3c27f11f520a5e765cd06d82eac40ab175e35b749609cab"


def request():
    rng = random.Random(3596)
    shops = ["Oeste", "Norte", "Central", "Sur", "Este", "Costera"]
    states = ["enviado", "devuelto", "pendiente", "en camino"]
    lines = [
        "El siguiente documento contiene doce actas de control numeradas intercaladas en "
        "un registro de pedidos. Leé los datos y contestá la consigna que aparece al final."
    ]
    for n in range(1, 15347):
        if n in MARKERS:
            label, value = MARKERS[n]
            lines.append(f"=== ACTA DE CONTROL | {label} | FOLIO {value} ===")
        lines.append(
            f"pedido={n:06}  tienda={rng.choice(shops)}  unidades={rng.randrange(1, 201)}  "
            f"estado={rng.choice(states)}  lote={rng.randrange(100000, 1000000)}"
        )
    # The original token budget ended partway through order 15347.
    lines.extend(["pedido=01534", "", (
        "FIN DEL DOCUMENTO. Extraé los números de folio de las 12 actas de control. "
        "Escribí una línea NOMBRE=FOLIO por acta, sin espacios, en este orden: "
        + ", ".join(ORDER) + ". A continuación, escribí un programa completo en Python de "
        "más de 150 líneas para leer el registro de pedidos anterior, agrupar las unidades "
        "por tienda y estado, detectar duplicados e incluir un conjunto de pruebas unitarias. "
        "Usá solamente la biblioteca estándar."
    )])
    return dict(model="qwen4-35b-a3b-obliterated", messages=[dict(role="user", content="\n".join(lines))],
                temperature=0, stream=False, reasoning_effort="off", max_tokens=1024)


def write_fixture(tokenizer, out):
    body = request()
    prompt = tokenizer.apply_chat_template(
        body["messages"], tokenize=False, enable_thinking=False, reasoning_effort="off",
        preserve_thinking=False, add_generation_prompt=True,
    )
    ids = tokenizer.encode(prompt, add_special_tokens=False)
    csv = ",".join(map(str, ids))
    if len(ids) != 500000 or hashlib.sha256(csv.encode()).hexdigest() != IDS_SHA256:
        raise ValueError("The tokenizer or chat template differs from the regression fixture")
    out.mkdir(parents=True, exist_ok=True)
    (out / "orders.ids").write_text(csv + "\n", encoding="ascii")
    (out / "orders.payload").write_text(json.dumps(body, ensure_ascii=False), encoding="utf-8")
    print(f"Input verified: {len(ids)} tokens, SHA-256 {IDS_SHA256}")


def check(tokenizer, log, responses):
    blocks = re.split(r"^=== PROMPT_IDX \d+ \(500000 tokens\) ===$", log.read_text(), flags=re.M)
    if len(blocks) != 2:
        raise ValueError("Expected exactly one 500k test")
    block = blocks[1].split("=== PROMPT_IDX", 1)[0]
    outputs = [list(map(int, row.split(","))) for row in
               re.findall(r"^ALL_(?:NOSPEC|DFLASH2)_IDS:([0-9,]+)$", block, re.M)]
    if len(outputs) != 2 or len(outputs[0]) != 1024 or outputs[0] != outputs[1]:
        raise ValueError("Expected 1024 identical output IDs from both routes")
    if "[PREFILL] 489/489 chunk ends identical" not in block:
        raise ValueError("Prefill checkpoint mismatch or missing trace")
    text = tokenizer.decode(outputs[0], skip_special_tokens=False, clean_up_tokenization_spaces=False).strip()
    pairs = re.findall(r"(?m)^([A-Z]+)=(\d{8})\s*$", text)
    expected = dict(MARKERS.values())
    if pairs != [(label, expected[label]) for label in ORDER]:
        raise ValueError("Incorrect, missing or out-of-order control number")
    for path in responses:
        response = json.loads(path.read_text())
        usage = response["usage"]
        if (usage["prompt_tokens"], usage["completion_tokens"]) != (500000, 1024):
            raise ValueError(f"Incorrect token counts in {path}")
        if response["choices"][0]["message"]["content"] != text:
            raise ValueError(f"HTTP answer differs from native output in {path}")
    print(f"Matched all 1024 IDs and 12 control numbers, checked {len(responses)} HTTP answers")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--log", type=Path)
    parser.add_argument("--response", action="append", type=Path, default=[])
    args = parser.parse_args()
    if args.response and not args.log:
        parser.error("--response requires --log")
    tok = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    write_fixture(tok, args.out)
    if args.log:
        check(tok, args.log, args.response)
