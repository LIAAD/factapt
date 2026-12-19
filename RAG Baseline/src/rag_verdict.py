"""Simple RAG baseline: one LLM call per claim span returns Supported, Refuted or NEI.

Evidence (--docs):
  claim   the first --k distinct news items retrieved with the claim span as the query
          (Evidence Retrieval: retrieve_lusa.py --query claim). This is the RAG baseline.
  factpt  the news items FACT-PT retrieved for the same claim span with its generated questions
          (data/factpt_runs.json), so the LLM verdict is compared with the two classifiers and
          the verdict rule on the same evidence.

Model (--backend), any OpenAI-compatible chat endpoint:
  openrouter  google/gemma-4-31b-it, FACT-PT's default writer. Key: OPENROUTER_API_KEY.
  amalia      AMALIA-9B-0626-DPO served by vLLM (for example on Modal): AMALIA_URL (base URL
              ending in /v1), AMALIA_MODEL (served name) and, if needed, AMALIA_API_KEY.
The variables are read from the environment or from a .env file in "RAG Baseline/".

Output: outputs/verdicts_<docs>_<backend>.json. Re-running resumes: claim spans already in the
file are skipped.
"""

import argparse
import json
import os
import re
import time
import urllib.error
import urllib.request

from dotenv import load_dotenv

from comum import (CLAIM_RANKINGS, DOCS_DIR, FACTPT_RUNS, LABELS, OUTPUTS_DIR, STAGE_DIR, ler_json,
                   test_spans)

load_dotenv(STAGE_DIR / ".env")

MAX_CHARS = 6000   # per document; median LUSA article in results.json is 2,871 characters

SYSTEM = (
    "És um verificador de factos. Recebes uma afirmação em português europeu, a data em que foi "
    "feita e notícias da agência LUSA publicadas antes dessa data. Decide, apenas com base nessas "
    "notícias, se a afirmação é:\n"
    "- Supported: as notícias confirmam a afirmação;\n"
    "- Refuted: as notícias contradizem a afirmação;\n"
    "- NEI: as notícias não chegam para decidir, ou há evidência em ambos os sentidos.\n"
    "Não uses conhecimento externo. Responde só com JSON: "
    '{"verdict": "Supported" | "Refuted" | "NEI", "justification": "<uma ou duas frases>"}'
)

BACKENDS = {
    "openrouter": dict(url="https://openrouter.ai/api/v1", model="google/gemma-4-31b-it",
                       key_env="OPENROUTER_API_KEY"),
    "amalia": dict(url=os.environ.get("AMALIA_URL", ""), model=os.environ.get("AMALIA_MODEL", ""),
                   key_env="AMALIA_API_KEY"),
}


def user_prompt(row, docs):
    partes = [f"Afirmação: {row['claim_span']}", f"Data da afirmação: {row['date'].isoformat()}",
              "Notícias:"]
    for i, d in enumerate(docs, 1):
        texto = (d.get("content") or "")[:MAX_CHARS]
        partes.append(f"[{i}] {d.get('headline', '')} ({(d.get('published_at') or '')[:10]})\n{texto}")
    if not docs:
        partes.append("(nenhuma notícia encontrada)")
    return "\n\n".join(partes)


def chat(backend, system, user, retries=5):
    cfg = BACKENDS[backend]
    if not cfg["url"] or not cfg["model"]:
        raise SystemExit("set AMALIA_URL and AMALIA_MODEL for --backend amalia")
    headers = {"Content-Type": "application/json"}
    key = os.environ.get(cfg["key_env"], "")
    if key:
        headers["Authorization"] = f"Bearer {key}"
    elif backend == "openrouter":
        raise SystemExit("set OPENROUTER_API_KEY in the environment")
    body = json.dumps(dict(model=cfg["model"], temperature=0, max_tokens=400, messages=[
        {"role": "system", "content": system}, {"role": "user", "content": user}])).encode()
    delay = 4
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(cfg["url"].rstrip("/") + "/chat/completions", data=body, headers=headers)
            with urllib.request.urlopen(req, timeout=300) as resp:
                data = json.load(resp)
            return data["choices"][0]["message"]["content"] or "", data.get("model", cfg["model"])
        except (urllib.error.URLError, TimeoutError, KeyError, json.JSONDecodeError) as err:
            if attempt == retries:
                raise
            print(f"  retry {attempt} after {err!r}")
            time.sleep(delay)
            delay = min(delay * 2, 60)


# When the answer is not valid JSON, its final conclusion is taken: the label in English or its
# Portuguese form ("a afirmação é refutada"), whichever comes last. "não é suportada" is not read as
# Supported. The JSON template, which some answers repeat, is removed first.
TEMPLATE = re.compile(r'"Supported"\s*\|\s*"Refuted"\s*\|\s*"NEI"')
FALLBACK = {
    "Supported": re.compile(r"\bSupported\b|(?<!não é )(?<!não foi )(?:suportad|confirmad)[ao]", re.I),
    "Refuted": re.compile(r"\bRefuted\b|refutad[ao]|contradit[ao]", re.I),
    "NEI": re.compile(r"\bNEI\b|informação insuficiente|evidência insuficiente|"
                      r"não (?:há|existe) (?:informação|evidência) suficiente", re.I),
}


def parse(answer):
    """(verdict, parsed_json): the JSON verdict, else the last conclusion in the text, else NEI."""
    m = re.search(r"\{.*\}", answer, re.S)
    if m:
        try:
            v = json.loads(m.group(0)).get("verdict", "")
            for label in LABELS:
                if str(v).strip().lower() == label.lower():
                    return label, True
        except (json.JSONDecodeError, AttributeError):
            pass
    texto = TEMPLATE.sub("", answer)
    ultimo = max(((m.start(), label) for label, rx in FALLBACK.items() for m in rx.finditer(texto)),
                 default=None)
    return (ultimo[1] if ultimo else "NEI"), False

def claim_documents(span_id, k):
    """First k distinct news items of the claim-span ranking (reissues already collapsed by
    retrieve_lusa.py), read from the shared document cache; items with no content are skipped."""
    ranking = ler_json(CLAIM_RANKINGS / f"{span_id}.json")["results"]
    docs = []
    for hit in ranking:
        if len(docs) == k:
            break
        path = DOCS_DIR / f"{hit['doc_id']}.json"
        doc = ler_json(path) if path.exists() else {}
        if (doc.get("content") or "").strip():
            docs.append(dict(lusa_doc_id=hit["doc_id"], headline=doc.get("headline") or "",
                             published_at=doc.get("published_at") or "", content=doc["content"]))
    return docs


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--docs", choices=["claim", "factpt"], required=True)
    ap.add_argument("--backend", choices=list(BACKENDS), required=True)
    ap.add_argument("--reparse", action="store_true",
                    help="recompute the verdicts from the stored answers, without new calls")
    ap.add_argument("--k", type=int, default=10,
                    help="news items per claim span with --docs claim (default 10; FACT-PT keeps "
                         "9.8 on average on these 26 claim spans)")
    args = ap.parse_args()

    rows = test_spans()
    path = OUTPUTS_DIR / f"verdicts_{args.docs}_{args.backend}.json"
    if args.reparse:
        stored = json.loads(path.read_text(encoding="utf-8"))
        for x in stored:
            x["pred"], x["parsed_json"] = parse(x["answer"])
        path.write_text(json.dumps(stored, ensure_ascii=False, indent=1), encoding="utf-8")
        print("re-parsed", path)
        return
    if args.docs == "factpt":
        runs = {x["id"]: x["documents"] for x in ler_json(FACTPT_RUNS)}
        found = {r["id"]: runs[r["id"]] for r in rows}
    else:
        found = {r["id"]: claim_documents(r["id"], args.k) for r in rows}

    OUTPUTS_DIR.mkdir(exist_ok=True)
    done = {x["id"]: x for x in json.loads(path.read_text(encoding="utf-8"))} if path.exists() else {}
    for row in rows:
        if row["id"] in done:
            continue
        docs = found[row["id"]]
        answer, model = chat(args.backend, SYSTEM, user_prompt(row, docs))
        pred, clean = parse(answer)
        done[row["id"]] = dict(id=row["id"], gold=row["gold"], pred=pred, parsed_json=clean,
                               n_docs=len(docs), doc_ids=[d["lusa_doc_id"] for d in docs],
                               model=model, answer=answer)
        print(f"{row['id']}: gold {row['gold']:9s} pred {pred:9s} ({len(docs)} docs)")
        path.write_text(json.dumps([done[r["id"]] for r in rows if r["id"] in done],
                                   ensure_ascii=False, indent=1), encoding="utf-8")
    print("saved", path)


if __name__ == "__main__":
    main()
