# RAG Baseline

> Is FACT-PT's multi-stage pipeline better than a simple retrieval-augmented generation (RAG)
> baseline that searches with the claim and asks one language model for the verdict?

FACT-PT generates verification questions, retrieves LUSA news items with them, classifies each
item's relevance and each passage's relation to the claim span with two fine-tuned encoders, and
derives the verdict with a fixed rule. This stage compares it with a single-prompt baseline:

1. **Retrieve** LUSA news items with the **claim span** as the query: the same search API, hybrid
   ranking, temporal cutoff (up to the day before the claim) and reissue collapse as the
   [Evidence Retrieval](../Evidence%20Retrieval/) stage (`retrieve_lusa.py --query claim`).
2. **Generate the verdict**: the claim span, its date and the first 10 distinct news items (each
   cut at 6,000 characters; FACT-PT keeps 9.8 items per claim span on average) are given to
   **Gemma 4 31B IT** (`google/gemma-4-31b-it`, FACT-PT's default writer, through OpenRouter) with
   temperature 0, which answers Supported, Refuted or NEI in JSON. The prompt is in
   [`src/rag_verdict.py`](src/rag_verdict.py).

A second condition gives the same model **the news items FACT-PT itself retrieved** with its
generated questions, so the LLM verdict is compared with the classifiers and the verdict rule on
the same evidence.

Both are evaluated on the **26 test claim spans** of CLEVER's test partition (11 Supported,
6 Refuted, 9 NEI), the same claim spans as FACT-PT's end-to-end verdicts, with the same reference
verdicts.

## Results

Macro-F1 with percentile 95% CIs from 10,000 bootstrap resamples of the 26 claim spans (seed 42);
the difference from FACT-PT is paired (same resamples).

| System | Evidence | Correct | Macro-F1 [95% CI] | F1 Sup. | F1 Ref. | F1 NEI | Predicted S/R/NEI | Diff. vs FACT-PT [95% CI] |
|---|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| FACT-PT | Generated questions | 11/26 | 0.329 [0.189, 0.452] | 0.571 | 0.000 | 0.417 | 10/1/15 | — |
| RAG (Gemma 4 31B IT) | Claim span, top 10 | 13/26 | 0.455 [0.257, 0.638] | 0.625 | 0.222 | 0.519 | 5/3/18 | +0.126 [−0.072, 0.328] |
| LLM verdict (Gemma 4 31B IT) | FACT-PT's news items | 10/26 | 0.352 [0.160, 0.526] | 0.429 | 0.182 | 0.444 | 3/5/18 | +0.022 [−0.187, 0.230] |
| RAG (AMALIA-9B-0626-DPO) | Claim span, top 10 | 6/26 | 0.250 [0.083, 0.398] | 0.429 | 0.222 | 0.100 | 3/12/11 | −0.079 [−0.292, 0.136] |
| LLM verdict (AMALIA-9B-0626-DPO) | FACT-PT's news items | 10/26 | 0.372 [0.180, 0.546] | 0.308 | 0.353 | 0.455 | 2/11/13 | +0.042 [−0.180, 0.273] |

## Installation

Python 3.12 or later. The scripts use the standard library and `python-dotenv`:

```bash
pip install -r requirements.txt
```

## Inputs

These are **required inputs, not public fixtures**: CLEVER and the LUSA News Corpus are
available on request, as for the other stages.

```text
../CLEVER/clever_test.json                                    # CLEVER test partition (26 claim spans)
../Evidence Retrieval/outputs/lusa_top20_claim/<span_id>.json # claim-span rankings
../Evidence Retrieval/outputs/lusa_docs/<doc_id>.json         # LUSA document cache
data/factpt_runs.json                                         # stored FACT-PT runs on the 26 claim spans
```

`factpt_runs.json` is a JSON list with one stored FACT-PT run per test claim span: `id`,
`claim_span`, `questions`, `verdict` and `documents` (each with `lusa_doc_id`, `headline`,
`published_at`, `content`, `relevance` and the classified passages). It holds LUSA text and is
provided on request; it is needed only for the second condition and for the FACT-PT row.

## Reproduce

Run from `RAG Baseline/`.

**1. Claim-span rankings** (needs the institution's VPN and the LUSA `.env` described in the
[Evidence Retrieval reproducibility guide](../Evidence%20Retrieval/docs/REPRODUCIBILITY.md)).
If `lusa_top20_claim/` is already there for the test claim spans, skip this step.

```bash
cd "../Evidence Retrieval"
python src/build_gold_questions.py
python src/retrieve_lusa.py --query claim --output-dir outputs/lusa_top20_claim
cd "../RAG Baseline"
```

**2. Model access.** Create a `.env` in `RAG Baseline/` (never commit it):

```dotenv
OPENROUTER_API_KEY=<your_key>
# Optional, for --backend amalia (AMALIA-9B-0626-DPO served by vLLM, e.g. on Modal):
AMALIA_URL=<base URL ending in /v1>
AMALIA_MODEL=<served model name>
AMALIA_API_KEY=<key, if the endpoint needs one>
```

**3. Verdicts and scores.**

```bash
python src/rag_verdict.py --docs claim  --backend openrouter   # RAG baseline
python src/rag_verdict.py --docs factpt --backend openrouter   # same evidence as FACT-PT
python src/score.py                                            # writes outputs/RESULTS.md
```

`rag_verdict.py` writes `outputs/verdicts_<docs>_<backend>.json` (verdict, raw answer and the
news items used, per claim span) and resumes where it stopped if run again. Each run sends the
claim span and LUSA text to the model provider.

## Notes

- One CLEVER test article has the publication date `13 mai` with no year; 2025, the year of every
  other test article, is assumed.
- OpenRouter routes each call to one of several providers, so repeated runs at temperature 0 may
  differ slightly. The model returned by each call is stored in the output file.
- Answers that are not valid JSON (none of Gemma's, 9 of AMALIA's 52) are read for their final
  conclusion: the last label named, in English or in Portuguese ("a afirmação é refutada"), with
  "não é suportada" not read as Supported. `python src/rag_verdict.py --docs ... --backend ... --reparse`
  recomputes the verdicts from the stored answers. The score report says how many there were.
- AMALIA was run on the vLLM server that serves FACT-PT (`amalia-base`, 32,768-token context); the
  longest prompt is about 52,000 characters.
