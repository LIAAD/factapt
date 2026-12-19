"""Paths, the 26 test claim spans and their reference verdicts, shared by the RAG scripts.

The test claim spans are those of CLEVER's test partition (clever_test.json), the same 26 used to
evaluate the classifiers and FACT-PT's verdicts. A claim span is identified as in the other
stages: the claim's `id`, followed by `_s<i>` when the claim has several spans.
"""

import json
import sys
from datetime import date
from pathlib import Path

STAGE_DIR = Path(__file__).resolve().parents[1]          # RAG Baseline/
REPO_DIR = STAGE_DIR.parent
CLEVER_DIR = REPO_DIR / "CLEVER"
RETRIEVAL_DIR = REPO_DIR / "Evidence Retrieval" / "outputs"
CLAIM_RANKINGS = RETRIEVAL_DIR / "lusa_top20_claim"       # retrieve_lusa.py --query claim
DOCS_DIR = RETRIEVAL_DIR / "lusa_docs"
FACTPT_RUNS = STAGE_DIR / "data" / "factpt_runs.json"     # stored FACT-PT runs (on request)
OUTPUTS_DIR = STAGE_DIR / "outputs"

LABELS = ["Supported", "Refuted", "NEI"]
MESES = {"jan": 1, "fev": 2, "mar": 3, "abr": 4, "mai": 5, "jun": 6,
         "jul": 7, "ago": 8, "set": 9, "out": 10, "nov": 11, "dez": 12}


def ler_json(path):
    if not path.exists():
        sys.exit(f"Falta {path} (ver o README).")
    return json.loads(path.read_text(encoding="utf-8"))


def parse_date(texto):
    """CLEVER publication_time, e.g. '05 mai 2025'. One test article has '13 mai' with no year:
    2025, the year of every other article of the test partition, is assumed."""
    partes = texto.split()
    if len(partes) == 2:
        partes.append("2025")
    dia, mes, ano = partes
    return date(int(ano), MESES[mes.lower()[:3]], int(dia))


def test_spans():
    """[{id, claim_span, date, gold}] for the 26 test claim spans, in CLEVER order."""
    rows = []
    for artigo in ler_json(CLEVER_DIR / "clever_test.json"):
        for item in artigo["items"]:
            if not (item.get("claim") and item.get("claim_span")):
                continue
            spans = item["claim_span"] if isinstance(item["claim_span"], list) else [item["claim_span"]]
            for i, span in enumerate(spans):
                rows.append(dict(id=item["id"] if len(spans) == 1 else f"{item['id']}_s{i}",
                                 claim_span=span["text"], gold=span["verification"],
                                 date=parse_date(artigo["publication_time"])))
    return rows
