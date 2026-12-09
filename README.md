# AI-Powered SEC Filing Assistant

Retrieval-augmented question answering with verifiable evidence over US SEC corporate filings.

BT4103 Business Analytics Capstone, School of Computing, NUS. Team 8, AY26/27 Semester 1.

## Overview

Publicly listed companies file annual reports (Form 10-K) and quarterly reports (Form 10-Q) with the US Securities and Exchange Commission, the federal regulator whose role is similar to MAS and SGX RegCo in Singapore. These filings cover business operations, financial performance, risk factors, management discussion and analysis, and regulatory matters. They are valuable to analysts but long and hard to search, so answering a focused question often means reading across several sections and filings.

This project builds an assistant that answers natural-language questions about the filings and cites the exact filing and section behind each answer, so a response can be traced back to its source rather than trusted blindly.

## Problem

General-purpose LLMs can summarise filings, but their answers are not always traceable and can include unsupported statements. Keyword search misses answers when the question is worded differently from the filing. A useful assistant needs to understand natural-language questions, retrieve the relevant passages from large filings, generate concise and accurate answers, name the filing and section supporting each answer, and keep hallucinations low.

## Objectives

1. Data pipeline. Collect and preprocess a selected set of 10-K filings from SEC EDGAR, with 10-Q as a later extension.
2. Retrieval system. Implement and compare keyword search, BM25, dense embedding retrieval, and hybrid retrieval.
3. Generative QA with citations. A RAG system that generates answers grounded only in retrieved passages, with explicit source attribution.
4. Answer reliability. Improve responses with reranking, query decomposition, hallucination detection, and answer verification.
5. Evaluation. Curate a domain-specific benchmark and compare configurations using standard quantitative metrics.

## Data

All data comes from public SEC EDGAR filings, so no proprietary or subscription databases are needed.

- Industry: technology sector only. A single industry is a deliberate choice, since tech peers share unusually similar risk-factor and MD&A language, which makes the near-duplicate retrieval problem harder and makes cross-company questions genuinely comparable.
- Companies: 15 US-listed tech firms, listed in `config/companies.txt`: Apple, Microsoft, Broadcom, Alphabet, Meta, Amazon, Oracle, Salesforce, Adobe, Cisco, Texas Instruments, Micron, Intuit, ServiceNow, Palo Alto Networks. The list spans consumer hardware, cloud and enterprise software, semiconductors, networking and cybersecurity, so a cross-company question has something to compare rather than fifteen versions of the same business.
- History: fiscal years 2021 to 2025, so 5 filings per firm.
- Documents: Form 10-K for the core system and all evaluation. Form 10-Q is a future extension, layered in once the 10-K pipeline is validated, and is not part of the benchmark or the comparative results.
- Corpus size: 75 filings in scope, small enough to index on a laptop and large enough for meaningful retrieval evaluation.
- Key sections: Item 1 (Business), Item 1A (Risk Factors), Item 7 (MD&A), Item 8 (Financial Statements and notes), and other relevant sections.

The scope is set in fiscal years, not filing years, because that is the axis questions are asked on. The two differ: Adobe, Alphabet, Amazon, Meta, ServiceNow and Texas Instruments close their books in November or December and file the following January or February, so their fiscal 2025 report is a 2026 filing while Apple's is a 2025 filing. Selecting on filing date would give those six a different set of years from the other nine, producing a corpus that looks complete at 5 filings per firm but cannot answer a single question across all fifteen.

The download therefore searches EDGAR over filing years, which is how EDGAR indexes, then narrows the result to the fiscal years in scope by reading each filing's `period_of_report`. `DEFAULT_FISCAL_YEARS` sets the scope and `DEFAULT_FILING_YEARS` sets the search window, which runs one year longer to reach the December filers. Every download prints a fiscal-year coverage table naming any year that is missing a company, so a gap is seen when the corpus is built rather than inferred later from a thin answer.

The corpus is rectangular: fiscal years 2021 to 2025, all 15 companies in each, 75 filings with no gaps and nothing outside the scope. `FilingRecord.fiscal_year` gives the year directly, and `iter_chunks(fiscal_years=...)` filters on it.

Large data stays outside version control (see `.gitignore`). Teammates can use
the shared frozen snapshot below for evaluation, or run the pipeline to build
a new corpus.

### Shared frozen evaluation dataset

The [evaluation data v1 release](https://github.com/niclow236/bt4103-team8-sec-filing-assistant/releases/tag/data/evaluation-v1)
shares the exact inputs used by #155 and #182: **150 team questions, 12,579 XBRL
questions, 28,289 processed passages from 75 filings, and 41,710 XBRL facts**.
Download the **`sec-eval-150-12579-v1.tar.gz`** asset (about 9.2 MB).
The generated questions and their matching corpus travel together because
question evidence refers to specific chunk IDs. Pulling Git alone does not
download these ignored files.

Use a fresh evaluation clone to keep this snapshot separate from an existing
local corpus. The recorded code commit provides a compatible starting point:

```bash
git clone https://github.com/niclow236/bt4103-team8-sec-filing-assistant.git sec-filing-eval-v1
cd sec-filing-eval-v1
git checkout 0a205d0c8c5fc6dfc4d6cafce1db6acf12ff8e4b
gh release download data/evaluation-v1 --repo niclow236/bt4103-team8-sec-filing-assistant --dir downloads/evaluation-v1
tar -xzf downloads/evaluation-v1/sec-eval-150-12579-v1.tar.gz --strip-components=1
python verify_data_snapshot.py
```

Browser download and checksum instructions are also on the release page and
in the archive's `DATA_SNAPSHOT_README.md`. The verifier uses only Python's
standard library; it checks file hashes, question/passage counts and IDs,
evidence membership, and unexpected processed JSON files.

Inside that clone, do steps 2 to 4 of [Getting started](#getting-started)
(virtual environment, dependencies, `.env`), then build the machine's search
indexes once:

```bash
python -m src.retrieval bm25
python -m src.retrieval embed
python -m src.retrieval check
```

The processed filings, frozen questions and facts store are already supplied.
Keep them unchanged when reproducing this dataset; rebuilding the pipeline or
regenerating the benchmark creates a new data identity. Each teammate configures
their own answer provider/key and uses a new run ID with their own indexes.
The repository copy of the verifier is
[tools/verify_data_snapshot.py](tools/verify_data_snapshot.py).

Published v1 assets stay frozen. A changed corpus or question set gets a new
snapshot/release version and updated hashes, so everyone can name exactly
which dataset their results use.

### Final handover: clean rebuild and reported-result reproduction

There are two different reproducibility tasks. A **clean rebuild** downloads
the filings that EDGAR serves now and proves the pipeline can recreate a valid
corpus. An **exact audit of the reported results** uses the frozen evaluation
snapshot and the final handover archive; rebuilding from the live service is
not an exact substitute for the inputs that were measured.

To rebuild the corpus from an empty checkout, clone the repository and check
out the final release tag in place of `RELEASE_TAG`:

```bash
git clone https://github.com/niclow236/bt4103-team8-sec-filing-assistant.git
cd bt4103-team8-sec-filing-assistant
git checkout RELEASE_TAG
```

Then do steps 2 to 4 of [Getting started](#getting-started) (virtual
environment, dependencies, and `.env` with `EDGAR_IDENTITY` set), and run:

```bash
python -u -m src.pipeline rebuild --clean
python -u -m src.retrieval facts --refresh
python -u -m src.retrieval benchmark
python -u -m src.retrieval bm25
python -u -m src.retrieval embed
python -u -m src.retrieval check
```

`rebuild --clean` removes only the three generated corpus stages under `data/`,
then downloads, parses, chunks, and runs the corpus gate. The generated XBRL
benchmark is tied to those passages. A different live filing or parser output
therefore creates a new data identity and must use a new run ID; do not label it
as a byte-for-byte reproduction of the published matrix.

For the reported **`full-matrix-20261021`** figures, start from a clean clone,
download and verify the [evaluation data v1 release](https://github.com/niclow236/bt4103-team8-sec-filing-assistant/releases/tag/data/evaluation-v1)
as described above, then build and check the local indexes. Run the frozen
protocol at its two recorded source commits:

```bash
git checkout 9e63d5f5af58f5427a5f2e4951795774b2e7876b
HF_HUB_OFFLINE=1 python -u -m src.evaluation.full_ablation retrieval \
  benchmark/questions.jsonl benchmark/generated.jsonl \
  --require-decision-benchmark --run-id NEW_RUN_ID --device cpu \
  --workload-note "describe hardware and concurrent work"

git checkout cfcb8861e3fe32075d8ef753b4022ccb2b9880fb
python -u -m src.evaluation.full_ablation answers results/NEW_RUN_ID \
  --provider soclaas --model qwen3.6:35b \
  --judge-provider mistral --judge-model ministral-8b-2512
python -m src.evaluation.full_ablation rescore results/NEW_RUN_ID
```

Use `--device mps` on the Apple measurement machine. Both API keys must be in
the local `.env`; they are never written to results. This reruns the same
experiment, but hosted generation and judging are nondeterministic, so answer
metrics need not be byte-identical. The exact published native outputs will be
included in the final handover release asset and checked against the 48 hashes in
`docs/evaluation/full-matrix-20261021-manifest.json`. Its aggregate summary is
`docs/evaluation/full-matrix-20261021-summary.json`; limitations are recorded
both there and in [`results/README.md`](results/README.md).

Release maintainers create the archive only from a clean checkout of the tag.
Restore the originals from the
[`data/full-matrix-20261021-v1`](https://github.com/niclow236/bt4103-team8-sec-filing-assistant/releases/tag/data/full-matrix-20261021-v1)
supporting release first. Its `ORIGINALS_README.md` gives the download,
checksum, standalone verification, and extraction commands. Extract only into
the clean tagged checkout, not over another local corpus or index. Then run:

```bash
git checkout RELEASE_TAG
python tools/archive_handover.py create --tag RELEASE_TAG
# The command prints the exact archive path. Use that path as ARCHIVE below.
python tools/archive_handover.py verify \
  ARCHIVE \
  --tag RELEASE_TAG --commit "$(git rev-parse RELEASE_TAG^{commit})"
```

The creator refuses a tag that is not checked out, tracked changes, a missing or
changed native result, a missing benchmark, or a missing index manifest. It
exports the BM25 manifest without archiving the 40 MB sparse index and includes
the dense manifest; both index binaries remain rebuildable outputs. Upload the
`.tar.gz` and adjacent `.sha256` to the GitHub release for the same tag. The
default archive name is
`dist/sec-filing-assistant-handover-<safe-tag>.tar.gz`; characters such as `/`
in a tag become `-`. Verify a downloaded archive from a clean checkout of that
tag: the verifier binds the archived study manifest to the checkout's committed
copy. The command uses only Python's standard library, so project dependencies
do not need to be installed.

## Approach

The system is evaluated as a comparative study of at least two configurations, a baseline against the proposed solution. The main elements are document parsing with section-aware chunking, retrieval modelling that compares BM25 with dense and hybrid search, RAG generation with automated citations, and reliability techniques such as reranking and hallucination detection. Performance is measured on a manually built benchmark of representative questions paired with validated supporting passages.

## Deliverables

- Data and preprocessing pipeline, a reproducible Python pipeline for scraping, parsing, and chunking SEC filings.
- Indexed search repository, a vector or hybrid database storing processed chunks with their metadata.
- AI filing assistant engine, a RAG QA system that returns evidence-grounded answers with citations.
- Benchmarking dataset, manually verified ground-truth Q&A pairs with source passages.
- Comparative experimental results across retrieval methods (sparse, dense, hybrid) and system configurations.
- Interactive user interface, a web app built with Streamlit or Gradio for live demonstration.

## Tech stack

Python is the primary language. The team has no budget for paid APIs, so nothing the project requires needs a paid account. The embedding model and the search indexes run on the machine running the code, and so, by default, does the language model for a command or a notebook, with no account or key. Two hosted options answer in seconds rather than minutes: NUS SoC's SOCLAAS API, with a key from your SoC account, which SoC pays for, and Mistral's API, with an account and API key of your own. Mistral charges for API usage since December 2026, so that optional fallback needs billing set up on the account. The hosted app and the demo answer with SOCLAAS, with Mistral as the fallback. Exact versions are pinned in `requirements.txt`.

| Layer | What it uses |
|---|---|
| Filings | `edgartools` for EDGAR search, download and XBRL figures |
| Keyword search | `rank-bm25` |
| Dense search | `sentence-transformers` running `BAAI/bge-base-en-v1.5`, vectors stored in `chromadb` |
| Answer generation | a local model served by [Ollama](https://ollama.com), `llama3.2:3b` by default, [Mistral's API](https://docs.mistral.ai), `ministral-8b-2512` by default, or [SOCLAAS](https://soclaas-api.comp.nus.edu.sg), `qwen3.6:35b` by default |
| Talking to the model | LangChain's `ChatOllama` (`langchain-ollama`), `ChatMistralAI` (`langchain-mistralai`) and `ChatOpenAI` (`langchain-openai`) |
| Holding the answer to a shape | `pydantic`, whose JSON schema every provider decodes against |
| Tests | `pytest`, with `pytest-cov` to measure coverage |

Ollama is not a Python package, so it is installed separately; see [Setting up Ollama](#setting-up-ollama). SOCLAAS and Mistral need nothing beyond `requirements.txt` except your own key; see [Setting up SOCLAAS](#setting-up-soclaas) and [Setting up Mistral](#setting-up-mistral).

## Repository structure

The layout on `main`. Folders marked git-ignored exist only once a command has written them.

```
bt4103-team8-sec-filing-assistant/
├── README.md
├── GIT_WORKFLOW.md          # branching workflow and Git setup
├── AGENTS.md                # where coding agents find the issue tracker, labels and domain docs
├── requirements.txt
├── pytest.ini               # test settings: python -m pytest from the project root
├── .coveragerc              # coverage settings for python -m pytest --cov
├── .gitignore
├── .env.example             # template for local settings (copy to .env)
├── config/
│   └── companies.txt        # tickers the pipeline downloads
├── data/
│   ├── sample/              # for a small committed sample (none yet)
│   ├── raw/                 # full filings (git-ignored)
│   ├── interim/             # parsed sections (git-ignored)
│   ├── processed/           # chunks ready for indexing (git-ignored)
│   ├── index/               # built BM25 and Chroma indexes (git-ignored)
│   ├── sweep/               # the corpus cut and indexed at each size the sweep measures (git-ignored)
│   ├── downloads/           # the release archive the demo's prepare fetched (git-ignored)
│   └── diagnostics/         # why a run did what it did (git-ignored, on demand)
├── src/
│   ├── config.py            # project-wide paths, .env loading, EDGAR identity
│   ├── utils.py             # run logging, shared across packages
│   ├── pipeline/            # EDGAR download, parse, chunk
│   │   ├── __main__.py      #   entry point Python needs; defers to cli.py
│   │   ├── cli.py           #   THE command line: every command and what it runs
│   │   ├── constants.py     #   corpus scope, parser and chunker thresholds
│   │   ├── records.py       #   dataclasses passed between stages
│   │   ├── download.py      #   stage 1
│   │   ├── parse.py         #   stage 2
│   │   ├── chunk.py         #   stage 3
│   │   ├── passages.py      #   read passages back, for spot-checking
│   │   └── verify.py        #   gate: is the corpus fit to index?
│   ├── retrieval/           # BM25, dense, hybrid, and the opt-in reranker experiment
│   │   ├── __main__.py      #   entry point Python needs; defers to cli.py
│   │   ├── cli.py           #   the command line: embed, bm25, facts, check, benchmark
│   │   ├── base.py          #   the Retriever contract, the metadata pre-filter, ranking helpers
│   │   ├── constants.py     #   models, k values and fusion constants, in one place
│   │   ├── records.py       #   Query, RetrievedPassage, and what an index says of itself
│   │   ├── embedding_config.py #   the encoder settings passed together through index building and retrieval
│   │   ├── embed.py         #   builds the dense index, incrementally
│   │   ├── dense.py         #   searches the dense index
│   │   ├── bm25.py          #   builds and searches the BM25 index
│   │   ├── hybrid.py        #   fuses BM25 and dense results by reciprocal rank
│   │   ├── rerank.py        #   opt-in cross-encoder for the C5 experiment (#154); C4 stays the default
│   │   └── facts.py         #   XBRL figures from EDGAR into a table
│   ├── rag/                 # RAG engine and citations
│   │   ├── query.py         #   reads a question into a Query: tickers, fiscal years, question type
│   │   ├── prompt.py        #   renders the grounded prompt: numbered sources, the rules, the question
│   │   ├── generate.py      #   runs the prompt through Ollama, Mistral or SOCLAAS, streaming
│   │   ├── numeric.py       #   answers a numeric question from the facts store, citing the table
│   │   ├── decompose.py     #   searches a multi-filing question once per filing, then interleaves
│   │   ├── citations.py     #   resolves [n] markers back to the passages they were shown as
│   │   ├── verify.py        #   checks an answer's figures against the facts store
│   │   ├── answer.py        #   the entry point: route, retrieve, abstain or answer
│   │   ├── constants.py     #   company aliases, cue words, the prompt template, generation settings
│   │   └── records.py       #   GroundedAnswer, Generation, Answer, Citation and GenerationConfig
│   ├── evaluation/          # benchmark, metrics, and the evaluation and ablation commands
│   │   ├── __main__.py      #   entry point Python needs; defers to cli.py
│   │   ├── cli.py           #   python -m src.evaluation: answers a benchmark, reports abstentions
│   │   ├── harness.py       #   evaluate(): one configuration end to end through answer_question
│   │   ├── run.py           #   python -m src.evaluation.run: the C0-C4 retrieval ablation
│   │   ├── full_ablation.py #   python -m src.evaluation.full_ablation: the complete C0-C6 matrix (#44, #176)
│   │   ├── rerank_ablation.py #   python -m src.evaluation.rerank_ablation: the paired C4/C5 reranker experiment (#154)
│   │   ├── model_ablation.py #   python -m src.evaluation.model_ablation: E1-E3 embeddings and G1-G3 providers
│   │   ├── chunk_sweep.py   #   python -m src.evaluation.chunk_sweep: retrieval at four passage sizes
│   │   ├── report.py        #   python -m src.evaluation.report: a run's tables and charts, as Results shows them
│   │   ├── headlines.py     #   headline statistics from one saved run, never from live model calls (#165)
│   │   ├── breakdown.py     #   a run's scores by question type and difficulty (Results, #168)
│   │   ├── results.py       #   shared run-directory checks and the C/E/G comparison files
│   │   ├── metrics.py       #   Recall@k, nDCG, reciprocal rank, hard-negative accuracy
│   │   ├── quality.py       #   answer metrics (#47), with semantic judgement kept explicit
│   │   ├── provenance.py    #   the inputs and settings needed to reproduce a retrieval measurement
│   │   ├── artifacts.py     #   atomic JSON writes and reading plain or gzipped JSONL
│   │   ├── benchmark.py     #   loads benchmark/questions.jsonl, generates the XBRL one
│   │   └── records.py       #   BenchmarkQuestion and RunResult
│   ├── stack.py             # the named configurations, and the one way to build one
│   ├── demo/                # the demo's pinned snapshot: prepare, check, start (#51)
│   │   ├── __main__.py      #   entry point Python needs; defers to cli.py
│   │   ├── cli.py           #   python -m src.demo prepare | check | start
│   │   └── snapshot.py      #   what the demo pins, the offline check, and prepare
│   └── app/                 # the Streamlit app, and the viewer for saved answers
│       ├── main.py          #   entry point: streamlit run src/app/main.py; lists the pages
│       ├── app_pages/       #   one script per page
│       │   ├── ask.py       #     Ask: question, resolved filters, answer, retrieval trace
│       │   ├── compare.py   #     Compare: one question through two configurations, side by side (#39)
│       │   ├── browse.py    #     Browse: company/year/Item passage explorer
│       │   └── results.py   #     Results: saved benchmark metrics and ablation tables
│       ├── state.py         #   what is kept between reruns: corpus, indexes, stacks, answers
│       ├── components.py    #   what pages draw: answers, filters, trace, corpus passages
│       └── answers.py       #   renders evaluation answers as an HTML page to review
├── tests/                   # the pytest suite (see Running the tests)
├── logs/                    # terminal output of each run (git-ignored)
├── notebooks/               # exploration and experiments
│   ├── answers/             #   test questions and headline figures through the app's answer path; each writes a git-ignored results/
│   ├── mistral/             #   hosted Mistral models through the real RAG path; writes a git-ignored results/
│   ├── retrieval/           #   retrieval sweeps: FINAL_K, fusion weights, search text, table boost, common words, the chunk sweep at equal text
│   ├── test_data/           #   the team's 48 test questions
│   └── removed-results.json #   each result file that was once committed: its rows, checksum and git object
├── benchmark/               # ground-truth Q&A dataset
│   ├── schema.md            #   the fields a benchmark question must have
│   ├── questions.jsonl      #   team benchmark: the team's 150 questions
│   └── generated.jsonl      #   mechanical XBRL questions (git-ignored, regenerated)
├── results/                 # one folder per --run-id; git-ignored, except the two chunk-size sweep summaries
├── tools/                   # standalone scripts, run from the project root
│   ├── verify_data_snapshot.py #   checks an extracted frozen data snapshot, standard library only
│   ├── report_c6_rebase.py  #   publishes the paired C6 acceptance study (#173) from its frozen run
│   └── report_full_matrix.py #   audits and publishes the complete C0-C6 matrix (#176) after rescore
└── docs/                    # reports, measurements and references
    ├── full-ablation.md     #   the complete C0-C6 matrix: results, reproduction, limitations
    ├── c5-reranking.md      #   the C5 reranker experiment: protocol, gates and results
    ├── app-cold-start.md    #   how long the Streamlit app takes to open
    ├── mistral-free-tier-evaluation.md   # the hosted-model test behind the model choice
    ├── issue-46-review-resolution.md     # how the PR 114 review findings were resolved
    ├── evaluation/          #   published run summaries, manifests and the archived matrix report
    └── agents/              #   issue tracker, label and domain-doc conventions for coding agents
```

### How the pipeline is put together

One rule decides where code goes: **`cli.py` owns the command line, and nothing
else in `pipeline/` knows argparse exists.**

```
  python -m src.pipeline <command>
            │
            ▼
  __main__.py          the module Python requires to make a package runnable,
            │          and nothing more: it calls cli.main()
            ▼
  cli.py               every command, every option, and the orchestration each
            │          one needs. Reads argv, then calls plain functions.
            ▼
  download.py  parse.py  chunk.py  passages.py  verify.py
                         the work. No argparse, no argv, no main().
            │
            ▼
  constants.py  records.py
                         the values that tune the pipeline, and the dataclasses
                         the stages pass between each other.
```

The stages expose ordinary functions with named arguments, so the same code runs
from a notebook, from the retrieval stage, or from a test without anyone having
to fake an argument namespace. `cli.py` is where a string typed at a shell turns
into those arguments, and it is the only place that conversion happens.

That is stricter than it was. The command line used to be spread across three
places: a table of command descriptions in `__main__.py`, a parser builder per
command in `cli.py`, and a `main()` in each stage that glued them together. The
descriptions existed twice and all six had drifted from the modules they
described, which is what a second source of truth does given time. Now a
command's help text is read from the module docstring of whatever runs it, so
there is nothing to keep in step.

`rebuild` lives in `cli.py` rather than in a module of its own, because it is
nothing but the other commands run in order: composition of the command line, not
a stage of the pipeline.

Each file has one job, and no two have the same one:

| File | Purpose |
|---|---|
| `__main__.py` | the entry point Python requires, 14 lines, defers to `cli.py` |
| `cli.py` | the command line: arguments, dispatch, and `rebuild`'s orchestration |
| `constants.py` | corpus scope and the thresholds that tune parsing and chunking |
| `records.py` | the frozen dataclasses each stage writes and the next one reads |
| `download.py` | EDGAR to `data/raw/` |
| `parse.py` | raw HTML to Items in `data/interim/` |
| `chunk.py` | Items to passages in `data/processed/`, plus `iter_chunks` for readers |
| `passages.py` | read passages back and print them, for spot-checking |
| `verify.py` | the checks that decide whether the corpus is fit to index |

Nothing imports in a circle. `cli` depends on the stages, `verify` and `passages`
depend on the stages whose output they read, and the stages depend only on
`constants` and `records`.

## Getting started

These steps take a fresh computer to the app running in your browser. They use
the team's frozen corpus, so nothing has to be downloaded from EDGAR.

**You need:** Python 3.10 or newer, Git, and an NUS School of Computing account
for a SOCLAAS API key. See `GIT_WORKFLOW.md` for Git setup and the branching
workflow.

1. **Clone the repository.**

   ```bash
   git clone https://github.com/niclow236/bt4103-team8-sec-filing-assistant.git
   cd bt4103-team8-sec-filing-assistant
   ```

2. **Create and activate a virtual environment.**

   macOS or Linux:

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

   Windows (PowerShell):

   ```powershell
   py -m venv .venv
   .venv\Scripts\Activate.ps1
   ```

3. **Install the dependencies.**

   ```bash
   pip install -r requirements.txt
   ```

4. **Add your settings.** Copy the template:

   ```bash
   cp .env.example .env      # Windows: copy .env.example .env
   ```

   Then open `.env` and:

   - set `EDGAR_IDENTITY` to your own name and email, for example
     `EDGAR_IDENTITY=Jane Tan jane@example.com`. The SEC requires it on every
     request to EDGAR.
   - remove the `#` from `# SOCLAAS_API_KEY=` and paste your key after the `=`.
     [Setting up SOCLAAS](#setting-up-soclaas) shows how to make a key.
   - optionally, do the same for `# MISTRAL_API_KEY=`, the fallback when
     SOCLAAS is down. [Setting up Mistral](#setting-up-mistral) shows how.

   `.env` is git-ignored, so your keys stay on your computer.

5. **Download the data and build the search indexes.**

   ```bash
   python -m src.demo prepare
   ```

   This downloads the frozen corpus (about 9 MB), checks its hash, builds the
   keyword index, downloads the embedding model and builds the dense index.
   The dense index is the slow part: it takes several hours on a laptop CPU the
   first time. If it stops, run the command again and it picks up where it
   left off.

6. **Check that everything is in place.**

   ```bash
   python -m src.demo check
   ```

   Every line should pass. A missing Mistral key is only a warning.

7. **Start the app.**

   ```bash
   python -m src.demo start
   ```

   The app opens in your browser at <http://localhost:8501>. The first
   question takes about 25 seconds while the embedding model loads; the ones
   after it are much faster.

[Running the demo](#running-the-demo) explains what `prepare`, `check` and
`start` do in detail. To confirm the code works on your machine, see
[Running the tests](#running-the-tests). To build your own corpus from EDGAR
instead of using the frozen one, see
[Building the corpus from EDGAR](#building-the-corpus-from-edgar).

## Running the tests

```bash
python -m pytest
```

That one command runs the whole suite. The tests need no network, no EDGAR
identity, no `.env` and nothing under `data/`: each builds its own small
corpus in a temporary directory, the dense-index tests replace the embedding
model with a deterministic stand-in, and a test of a command replaces the stage
the command calls. The suite takes a few minutes on a laptop. One test is the
exception. It counts tokens with the real bge tokenizer, downloaded from the
Hugging Face Hub, and skips on a laptop that cannot download it, since there is
nothing to count against (#64). The test of a case-variant `--out` for the
results report needs a folder that does not tell `MATRIX` from `matrix`.
Windows and a Mac's default filesystem are like that. Linux is not, so there
the test skips.

What the suite holds in place, and where (#49):

| What has to keep holding | Tested in |
|---|---|
| The chunk contract: a passage's id, its one Item, its size, the heading it sits under, a table's header on every part, and the fields a stored row carries | `tests/test_chunk_contract.py` |
| A filing is cut the same way in every process | `tests/test_chunk.py` |
| The metadata filter is applied before scoring, and selects the same passages in every retriever | `tests/test_base.py`, `tests/test_prefilter.py`, `tests/test_dense.py` |
| The order reciprocal rank fusion gives, worked out by hand | `tests/test_hybrid.py` |
| An index built against a different corpus is refused, BM25 and dense alike | `tests/test_index_guard.py` |
| A citation resolves to the passage the prompt numbered, and a marker the model invented is flagged and never shown as a source | `tests/test_rag_citations.py`, `tests/test_end_to_end.py`, `tests/test_app_components.py` |
| Recall, nDCG, reciprocal rank and hard-negative accuracy, worked out by hand | `tests/test_metrics.py` |
| The corpus gate fails on each fault it is for | `tests/test_verify.py`, `tests/test_verify_gate.py` |
| The stages together: one corpus from the chunker to a scored, cited answer | `tests/test_end_to_end.py` |

To see which code the tests reach, run them with coverage:

```bash
python -m pytest --cov
```

After the test results it prints a table of the files under `src/`, least
covered first, with the lines the tests never ran listed beside each. The
settings are in `.coveragerc`, so everyone measures the same code the same way,
branches included. `--cov-report=html` writes a browsable version to
`htmlcov/` instead, which git ignores. Coverage says which lines ran, not
whether a test checked what they did, so it shows where tests are missing
rather than proving the ones that exist are good. On 8 October 2026 it measured
94% across `src/`, over 1,718 tests. On 27 September it had measured 73%, with
the pipeline least covered: its command line and passage reader at 0%, the
downloader at 11% and the verifier at 25%. Those four are now at 99%, 100%,
100% and 98% (#49). The least covered file is `src/pipeline/parse.py`, at 63%:
what the tests do not reach there is the reading of a filing's HTML through
edgartools, which the suite has no filing to give.

## Building the corpus from EDGAR

The app runs on the frozen corpus that `python -m src.demo prepare` downloads.
To build a corpus yourself, run the pipeline below. It needs `EDGAR_IDENTITY`
set in `.env` (step 4 of [Getting started](#getting-started)); without it the
download stops immediately with a `MissingIdentityError`.

Download filings from EDGAR. Edit `config/companies.txt` first if you want a
different set of companies:

```bash
python -m src.pipeline download --dry-run   # what would this fetch?
python -m src.pipeline download --limit 1   # quick test: newest 10-K each
python -m src.pipeline download             # the full corpus
```

Filings land in `data/raw/<TICKER>/`, and every one is recorded in
`data/raw/manifest.jsonl`. The download is resumable, so re-running it skips
whatever is already on disk.

`--dry-run` answers "what would this fetch?" without fetching it. It still asks
EDGAR which filings exist, one index request per company, but downloads no
document and writes nothing, so a mistyped ticker or a wrong year range shows up
as a preview rather than as a long download you have to unpick from the manifest
afterwards.

Split the downloaded filings into their numbered Items:

```bash
python -m src.pipeline parse                 # every filing in the manifest
python -m src.pipeline parse --tickers AAPL  # just one company
python -m src.pipeline parse --force         # re-parse filings already done
```

This writes one JSON file per filing to `data/interim/<TICKER>/`, holding the
filing's metadata and one record per Item, with the text, table count, and how
confident the parser was about the Item's boundaries. It works from the files
already on disk and never calls EDGAR again, so it is cheap to re-run whenever
the preprocessing changes.

Some filers answer Item 8 with a single sentence pointing at the financial
statements printed under Item 15, so the Item is real but nearly empty. Oracle
does this in every year of the corpus. Those sections are marked `is_stub` and
carry a `resolved_from` pointer to the Item that holds the text, which chunking
follows, so the passage is stored once rather than copied into both Items.

The run ends with anything left over: a key Item that is missing from the
filing, still empty with nothing to fall back on, or flagged by the parser.
This matters when choosing companies, and it is what settles the ticker list.
Intel was dropped because it files a narratively organised 10-K with a
cross-reference index instead of Item headings, so its MD&A cannot be located by
Item boundaries at all, and an absent Item 7 would otherwise surface much later
as an unexplained retrieval failure. IBM was dropped for the same reason when
the list grew to fifteen: it answers Items 7, 7A and 8 with a pointer to an
exhibit filed alongside the 10-K, leaving 212 characters where the MD&A should
be. Applied Materials and Qualcomm fail more quietly, which is worse. Applied
Materials' Item 8 stops after 8,650 characters, so the financial statements are
simply absent; Qualcomm's Item 1 runs to 200,000 characters in one year because
the Item 1A boundary is missed, so its risk factors are indexed under the
citation for Item 1. Neither shows up as an error at download time, only as this
stage's closing summary.

Cut the parsed Items into the passages retrieval will search:

```bash
python -m src.pipeline chunk                  # every filing in data/interim/
python -m src.pipeline chunk --tickers AAPL   # just one company
python -m src.pipeline chunk --budget 1500    # try a different passage size
python -m src.pipeline chunk --force          # re-chunk filings already done
```

This writes one JSON file per filing to `data/processed/<TICKER>/`, holding
passages of roughly 1,800 characters. A passage never spans two Items, since a
citation has to name the Item it came from. Paragraphs are packed whole rather
than sliced at a character count, so passages land on sentence boundaries, and
each one carries the nearest heading above it so a passage taken from the middle
of Item 1A still knows which risk it sits under. Like parsing, this works only
from files already on disk, so it is cheap to re-run as the strategy changes.

`--budget` and `--overlap` are the two knobs the
[chunk-size sweep](#chunk-size-sweep) turns, on builds of its own under
`data/sweep/` rather than on `data/processed/`, and `--key-items-only` builds
a narrow index from the targeted Items alone, for comparison against the full
one.

Read the passages back, to see what retrieval will actually be searching:

```bash
python -m src.pipeline passages --tickers AAPL --item 7      # one company's MD&A
python -m src.pipeline passages --contains "supply chain"    # find a phrase
python -m src.pipeline passages --content-type table --full  # rebuilt tables in full
python -m src.pipeline passages --item 1A --limit 0 --json   # all of them, for piping
```

This reads `data/processed/` and writes nothing. It exists because a chunking
decision is hard to judge from the summary counts alone: whether a passage
begins mid-sentence, whether a table kept its column labels, whether a heading
was picked up, are all questions you have to read a passage to answer. The same
`--tickers`, `--item`, `--fiscal-years` and `--key-items-only` filters that
narrow an index narrow this too, so what you read is what a given index would
hold.

Every command above is also reachable through one entry point, which is the
quickest way to see what the pipeline can do:

```bash
python -m src.pipeline              # list the commands
python -m src.pipeline parse --help # options for one of them
```

### Building the whole corpus in one command

The three stages above are the right thing when you are working on one of them.
For everything else, including proving the corpus can be rebuilt from nothing,
there is one command that runs all of them and then checks the result:

```bash
python -m src.pipeline rebuild            # download, parse, chunk, then verify
python -m src.pipeline rebuild --clean    # delete data/ first, so it starts from empty
```

It exits non-zero if the corpus does not pass, so a rebuild cannot finish quietly
with a broken corpus. `--clean` removes `data/raw`, `data/interim` and
`data/processed` before starting; `data/sample` and `data/diagnostics` are left
alone. Without it the stages resume, which is faster but does not prove an empty
folder can be filled.

Measured on the fifteen-company corpus, 75 filings, over a home connection, with
`--clean` so nothing was resumed:

| Stage | Time | Notes |
|---|---|---|
| download | 2.1 min | 75 filings, held under the SEC's rate limit by edgartools |
| parse | 8 to 20 min | the expensive stage, and the one that varies: 75 filings of HTML, several megabytes each |
| chunk | 15s | pure text processing over the parsed Items |
| verify | 2.0 min | 15 EDGAR index requests plus 15 XBRL fetches, then ten checks over 28,000 passages |
| **total** | **10 to 25 min** | a resumed run skips the download and re-parses only what changed |

Parse is quoted as a range because it is CPU-bound and single-threaded: the same
75 filings took 7.9 minutes on an idle machine and 20.2 minutes on one that was
also running other work. Plan for the upper figure. Everything else is stable.

Parse dominates either way, and neither it nor chunk touches the network, so
re-running them after a preprocessing change costs no EDGAR traffic.

### Checking the corpus is fit to index

```bash
python -m src.pipeline verify
```

The stages report what they did. This asks whether the result can be trusted,
and exits non-zero when it cannot. It is the last thing to run before handing the
corpus to retrieval, and it takes no options: a gate you can narrow is one that
gets narrowed until it passes.

Ten checks, cheapest first:

| Check | What would fail it |
|---|---|
| coverage | a company missing from one fiscal year, a filing counted twice, or one outside the scope |
| stage parity | a filing that reached parse but not chunk, or a stray file no manifest line accounts for |
| key Items | Items 1, 1A, 7, 7A or 8 absent, or a stub with nothing to resolve to |
| chunk integrity | a duplicate passage id, a passage that cannot build a citation, a table row tracing to no source row |
| no prose lost | a paragraph of 200 characters or more in a chunked Item that reaches no passage, unless the chunker dropped it as a flattened copy of a table it rebuilt |
| no figure lost | a figure of four characters or more in a chunked Item's text that no passage of the filing prints, and whose digits the cells of the Item's table passages do not all cover |
| passage sizes | any table passage, or more than 0.5% of prose passages, past the 512 tokens bge reads, counted with the model's own tokenizer over the passage and its context header |
| statement titles | a filing whose balance sheet, income statement or cash flow statement carries no title a question could name it by |
| matches EDGAR | a filing disagreeing with EDGAR on CIK, form, filing date or period of report, or one in scope on EDGAR that was never downloaded |
| XBRL figures findable | a figure the filing reported to EDGAR that appears in no indexed passage |

The last one is the check that speaks to what the corpus is for. EDGAR publishes
the figures each filing reported, so they serve as an answer key: a number in
that key which appears in no passage is one no retrieval system built on this
corpus could ever cite, however good the retriever.

Because two of the checks query EDGAR, `verify` needs a network connection and
`EDGAR_IDENTITY` even though it downloads nothing. That is deliberate. The
strongest thing that can be said about a corpus is that it still agrees with its
source, and a filing can be amended after you fetch it.

A check that finds the corpus incomplete skips the per-file checks below it,
since each would report the same missing filing once per filing. Those are listed
as `SKIP` rather than left out, so a run that checked four things cannot be
mistaken for a clean bill of health on ten.

What verify does **not** fail on is imperfection the pipeline already handles: 6
of 5,428 tables cannot be rebuilt into grids -- Cisco's signature blocks and one
audit-matter paragraph laid out as a table -- and their text stays in the prose,
so nothing is lost. Those are reported as counts by the parse stage. A gate that
fired on them would cry wolf on every run.

## What the pipeline produces

All three stages are built. Each one writes to its own folder under `data/`,
and nothing downstream writes back into an earlier stage's folder.

| Stage | Command | Reads | Writes |
|---|---|---|---|
| Download | `python -m src.pipeline download` | `config/companies.txt` | `data/raw/<TICKER>/*.html`, `data/raw/manifest.jsonl` |
| Parse | `python -m src.pipeline parse` | the manifest and the raw HTML | `data/interim/<TICKER>/*.json` |
| Chunk | `python -m src.pipeline chunk` | `data/interim/<TICKER>/*.json` | `data/processed/<TICKER>/*.json` |

`python -m src.pipeline passages` sits outside that table on purpose: it reads
`data/processed/` and writes nothing, so it is an inspection command rather than
a stage.

A fourth folder, `data/diagnostics/`, holds output written to explain a run
rather than to feed the next stage, and is created only when something asks for
it. `python -m src.pipeline parse --table-debug` writes the HTML of every table
that could not be rebuilt to `data/diagnostics/table_failures/`, with an index
naming the reason for each, which is the only way to tell a merged cell from a
spacer row.

`data/raw/manifest.jsonl` holds one JSON object per filing. It is what makes the
download resumable, and it lets later stages see what is on disk without walking
the folder tree or calling EDGAR again:

```json
{"ticker": "AAPL", "cik": 320193, "company": "Apple Inc.", "form": "10-K",
 "filing_date": "2025-10-31", "accession_no": "0000320193-25-000079",
 "url": "https://www.sec.gov/Archives/edgar/data/320193/...",
 "path": "data/raw/AAPL/10-K_2025-10-31_0000320193-25-000079.html",
 "period_of_report": "2025-09-27"}
```

`filing_date` is when the filing was lodged; `period_of_report` is the fiscal
year it reports on. They differ by up to a year, so anything comparing companies
by fiscal year uses the second.

`path` is relative to the project root and always uses forward slashes, so a
manifest built on Windows still resolves on a teammate's Mac. Join it onto
`PROJECT_ROOT` to open the file.

Each `data/interim/<TICKER>/<filing>.json` carries the same filing metadata plus
a `sections` list, one entry per Item:

| Field | Meaning |
|---|---|
| `section_id` | the parser's name for the section, for example `part_ii_item_7` |
| `part`, `item` | `"II"` and `"7"` |
| `title` | the official Item title, used in citations |
| `text` | the Item's text |
| `n_chars`, `n_tables` | how big the Item is, and how many `<table>` elements it holds |
| `n_data_tables` | how many of those hold a grid of data rather than being a layout wrapper around a bullet point |
| `is_key_section` | whether this is one of the Items the project targets |
| `is_stub` | the Item is empty, or answers with a cross-reference rather than the disclosure |
| `resolved_from` | for a stub, the `section_id` that actually holds the text |
| `tables` | the Item's tables, rebuilt as grids of cells with their row and column labels intact. The grid is stored rather than a rendered table, because layout depends on the passage budget, which is a chunking decision |
| `confidence`, `detection_method`, `validated`, `warnings` | what the parser thought of its own boundary detection, kept so a bad answer can be traced back to a bad split |

Each `data/processed/<TICKER>/<filing>.json` carries the filing metadata again
plus a `chunks` list, one entry per passage:

| Field | Meaning |
|---|---|
| `chunk_id` | `<accession_no>_<section_id>_<index>`, unique across the corpus |
| `section_id`, `part`, `item`, `title` | which Item the passage was cut from, for the citation |
| `heading` | the nearest heading above the passage inside that Item |
| `text`, `n_chars` | the passage and its size |
| `chunk_index` | position within the Item, counting from 0 |
| `is_key_section` | whether the Item is one the project targets, so a narrow index can be built by filtering |
| `incorporated_into` | Items that answer with a cross-reference to this one |
| `content_type` | `"prose"` or `"table"`, so retrieval can weight tables when a question is numeric |
| `table_index`, `table_caption` | which table a table passage came from; `table_index` addresses that Item's `tables` list directly |

The corpus currently chunks to 28,203 passages over 75 filings: 17,588 of prose
and 10,615 of tables. Prose runs to a median of 1,527 characters and 95% of it
carries a heading; tables, cut to fit the embedding window, run to a median of
624 and 32%, since a table sits under a caption more often than under a heading.

Four things about that output are worth knowing before you build on it.

An Item that answers with a cross-reference produces no passages of its own, so
Oracle's Item 8 is empty and its Item 15 passages carry `incorporated_into:
["8"]` instead: the text is stored once and cited from either Item.

Financial tables are indexed as tables, not as prose. The extractor's plain text
runs a balance sheet together into a column of bare numbers with the row and
column labels stripped off, which leaves a figure like 245,122 with nothing to
say it is Microsoft's total revenue for 2024. The parse stage therefore rebuilds
each table as a grid, and those grids are chunked separately and marked
`content_type: "table"`, with the header repeated on every slice of a long one.
All but 6 of the tables that hold data rebuild cleanly, 5,422 of 5,428; where one
cannot, its flattened copy is left in the prose, where it is just harder to read.
A grid that rebuilds can still drop a cell: Meta's FY2021 table of marketable
securities comes back with a bare `$` where the filing prints 14,879. So a
flattened copy is only removed when every figure in it is wholly inside cells of
a table passage: every digit, and every comma between two digits in one cell
with both those digits, so that neither `$14` and `879` nor `$14,` and `879`,
from tables that have nothing to do with each other, pass for 14,879. The cost
is 26 flattened date headers kept in the prose, such as `June 30,2023`, where
the cells `June 30,` and `2023` ran together. A figure here is a
run of four or more digits and commas, such as `1,182`, and `python -m
src.pipeline verify` fails a corpus in which a removed copy held one that no
passage of its filing does. Anything shorter gets no such guarantee: a count of
46, or the 345 of a decimal such as 12.345. Nor does a figure that two
unrelated cells cover by meeting between two of its digits, such as `$14` and
`879` for `$14879`, or `$12,34` and `5,678` for `$12,345,678`, since that reads
exactly like two cells run together; no filing in the corpus has one.

That rate is measured against `n_data_tables`, not `n_tables`. Filers wrap
bullet points in a one-cell `<table>` to indent them, and Item 1A is written
almost entirely that way, so 3,121 of the 8,549 `<table>` elements in the corpus
are page formatting rather than data. Their text is already in the Item, so
skipping them loses nothing, and counting them as failed rebuilds would put the
figure around 63% and read as though a third of the financial statements were
broken. Where a
table arrives with no header row of its own, the first row is promoted to the
header if it reads as labels rather than figures, so that every piece of a split
table still says what its columns are.

Figures are punctuated the way the filing writes them, which takes one piece of
care. The rebuilt table hands back a year as the number 2026, indistinguishable
from 2,026 of anything, so a debt or lease maturity schedule would read "2,026"
where the filing says "2026". That is wrong on its face, and it also stops a
keyword search for the year from matching the row it belongs to. A column is
therefore stripped of its separators only when at least three of its values form
a run of consecutive years, which a column of amounts never does.

An Item that is merely short is not the same as an Item that is empty. Apple
answers Item 2 Properties in 488 characters of real fact, while Item 12 uses 303
characters to point at the proxy statement. Only the second is skipped, and the
test is whether the Item reads as a cross-reference rather than how long it is.

Every passage is sized to be read whole by the embedding model rather than
truncated by it. 1,800 characters is about 450 tokens of ordinary prose, inside
the 512-token limit most sentence-transformer models impose. These rules keep
passages there:

- A paragraph longer than the budget is split at sentence ends, and a sentence
  longer than the budget at its clause boundaries, so a cut never lands inside a
  sentence unless the sentence alone exceeds the budget.
- Text dense with figures is charged more of the budget than its length, because
  it tokenises at up to two and a half times the rate of prose. A paragraph whose
  visible characters are under 15% non-letters costs its length, as before; above
  that its cost rises until, at 35%, it is budgeted like a table.
- Tables get their own budget, derived from the prose one, and are split by rows
  and by columns with the header repeated on every piece. The caption line counts
  against that budget too, since it opens every piece.
- A header spanning every column -- "Fair Value Measurements at Reporting Date
  Using" above Total and Levels 1 to 3 -- is stated once, above the row labels,
  instead of inside every column label. Repeated, it took a median of a third of
  each table passage and cut many tables into one-row pieces.
- Every passage cut from a financial statement names that statement. The title
  comes from the filing's own heading above the table, read from the Item's
  markdown, and opens each part: "CONSOLIDATED BALANCE SHEETS (part 2 of 3)"
  where the passage holding Apple's "Total assets | $364,980" used to open
  "Financial Statements (part 2 of 3)" with an empty caption. Nothing in that
  passage said "balance sheet", so a question naming the statement could not
  match it, and neither a retriever nor the model could tell which statement
  the figures belonged to. A table with no heading above it, which is every
  note and schedule, keeps the caption it had.
- A table passage identical to another in the same Item is kept once. Filers do
  print a table twice, and in one Item the two would be the same vector indexed
  twice. Repeated prose keeps each occurrence's heading and source position,
  since its surrounding evidence can differ.
- The flattened copy of a table the parser rebuilt is dropped from the prose, so
  the same figures are not indexed twice, once unreadable. A block is judged a
  copy when cells of the Item's tables account for it, with no digit of any
  figure left over and each comma between two of its digits in one cell with
  both of them, and only tables that are cut into passages count.
- The blank lines between paragraphs count against the budget as well as the
  paragraphs, since they are in the passage too.
- Cells are rendered without alignment padding. Padding would be the largest
  single item in a wide table and carries no meaning to a model reading it.

The result, counted in bge's own tokens with the context header the encoder also
reads: **none of the 28,203 passages exceeds 512 tokens.** The largest prose
passage is 504 tokens and the largest table passage 385. `verify` checks this on
every run. Before the last of these rules, 287 prose passages were being
truncated, almost all of them flattened tables left in the text.

`CHUNK_CHAR_MINIMUM` sets how far a passage may run past the budget, since a
passage is closed only once it is over that minimum and one more paragraph can
then be added. It is held just above `HEADING_CHAR_LIMIT`, high enough that a
heading is never stranded as a passage of its own and low enough that
`CHUNK_CHAR_MINIMUM + CHUNK_CHAR_BUDGET` stays inside 2,048. Raise
`CHUNK_CHAR_BUDGET` only alongside a model whose context window is known to take
it.

### Keeping a record of a run

Every `download`, `parse` and `chunk` run copies its terminal output to
`logs/<command>-<timestamp>.log` and prints the path it used. The point is
traceability: a passage count quoted in a report or on a slide can be traced back
to the run that produced it, rather than to whatever is in the terminal
scrollback that day.

`logs/` is git-ignored, since these are records of what happened on one machine
rather than shared source.

For anything else worth capturing, `src/utils.py` offers the same machinery:

```python
from src.utils import run_log

with run_log("chunk-sweep") as path:
    ...        # everything printed in here also lands in logs/
```

Colour codes are stripped from the file but left on the terminal, so the log
stays readable in a text editor without the console losing its formatting.

The dataclasses behind all three files live in `src/pipeline/records.py`, so a
later stage can read a manifest line, an interim file, or a chunk by importing
the shape alone, without pulling in the download, parse, or chunk logic.

### Reading the corpus from the retrieval stage

A passage is stored knowing which Item it came from, but not which company or
year: that is held once per filing rather than repeated on all two hundred of
its passages. Indexing needs both on one record, so `iter_chunks` does the join:

```python
from src.pipeline.chunk import iter_chunks

for passage in iter_chunks(fiscal_years=range(2021, 2026)):
    passage["text"]          # what to embed
    passage["fiscal_year"]   # 2024, from period_of_report, not the filing date
    passage["ticker"]        # plus company, cik, form, filing_date, url,
    passage["item"]          # accession_no, part, title, heading, content_type
```

Every field needed to build a citation is on the record, so nothing has to go
back to the manifest at query time. Passing `fiscal_years` is what stops a
question like "compare these companies in FY2024" from quietly answering across
a mix of years; `tickers` and `key_items_only` narrow it the same way, the
latter matching the `--key-items-only` flag on the chunk command. Each record
also carries the `chunk_budget` and `chunk_overlap` its filing was cut with, so
an index can record the settings it was built from rather than assume them.

### Building the retrieval indexes

The retrieval stage has its own command line beside the pipeline's:

```bash
python -m src.retrieval embed    # dense index, data/index/chroma/
python -m src.retrieval bm25     # BM25 index, data/index/bm25.pkl
python -m src.retrieval facts    # XBRL figures, data/index/facts.parquet
python -m src.retrieval check    # does each index still match data/processed/?
```

`embed`, `bm25` and `check` read only `data/processed/`. `facts` queries EDGAR,
so it needs a network connection and `EDGAR_IDENTITY`.

`embed` is incremental. Each vector stores a digest of the exact text it was
encoded from, so a run encodes the passages that are missing, re-encodes those
whose text has changed, and removes vectors for passages the corpus no longer
holds. After a re-chunk, run `embed` again rather than `embed --rebuild`.
`--rebuild` re-encodes every passage and is only needed after changing the
embedding model. The first full build took 6.6 hours on a laptop CPU; the encoder
now sorts passages by length across 256 at a time before batching them, which
measured 1.19x faster with identical vectors. An interrupted run is resumed by
running it again, and a long one is best run in your own terminal, since a run
started from a tool session ends when that session does.

Each index records what it was built from: the dense one in
`data/index/chroma.manifest.json`, BM25 inside `bm25.pkl`. A retriever compares
that against `data/processed/` before searching and refuses an index that no
longer matches. `check` runs the same comparison for both and exits non-zero if
either should not be searched, so it is the command to run after pulling
changes to the pipeline.

`embed` also writes `data/index/chroma.truncated.json`, listing the passages
longer than the 512 tokens bge reads. Their stored text is whole, but their
vector covers only the first 512 tokens.

`facts --refresh` pulls the companies asked for again and replaces only their
rows. Companies not asked for, and any whose request fails, keep what is stored.
In a figure's row, `fiscal_year` is the year of the filing it was published in,
which is not necessarily the year the figure describes; use `current_year()`
or the `is_current_year` column for that.

### Searching the indexes

There is no search command; retrieval is called from code, the same way the RAG
stage and the evaluation harness call it. Every method takes a `Query` and
returns `RetrievedPassage` records, best first:

```python
from src.retrieval.bm25 import BM25Retriever
from src.retrieval.dense import DenseRetriever
from src.retrieval.hybrid import HybridRetriever
from src.retrieval.records import Query

hybrid = HybridRetriever(BM25Retriever.load(), DenseRetriever.load())
query = Query("How did revenue change?", top_k=8, tickers=("MSFT",), fiscal_years=(2024,))
for passage in hybrid.search(query):
    passage.rank, passage.score, passage.chunk_id, passage.sources
```

Three methods are built. `BM25Retriever` scores keywords, `DenseRetriever`
searches the bge vectors in Chroma, and `HybridRetriever` asks each of them for
their top 50 (`CANDIDATE_K`) and fuses the two lists by reciprocal rank, so
their scores, which are on different scales, are never compared directly. A
fused passage records in `sources` which methods returned it. All of them
satisfy the `Retriever` protocol in `base.py`, so the evaluation harness can
loop over them.

There was a fourth, a cross-encoder reranker (#21) that re-scored hybrid's top
50 with `ms-marco-MiniLM-L-6-v2`. Nothing on the answer path used it, so it was
measured before being wired in, and it did not put more answers in front of
the model. `notebooks/retrieval/rerank_comparison.py`, as of `ed62352`, writes
the rows:

| | Hybrid | Hybrid, reranked | Reranked, no table boost on its scores |
|---|---|---|---|
| Expected figure in the top 16, hand-written (28) | 28 | 27 | 27 |
| Its rank, median | 1 | 4.5 | 5 |
| Prose: expected terms found, mean (20) | 0.994 | 0.961 | 0.961 |
| Supporting chunk in the top 16 (225 benchmark questions, 3 from each filing) | 180 | 184 | 174 |
| Reciprocal rank, mean | 0.501 | 0.362 | 0.319 |
| Tables among the top 16, mean | 13.0 | 9.4 | 6.4 |

On the benchmark it gained 11 questions and lost 7, which 225 questions cannot
tell from no change, and it moved the passages hybrid had found down the list.
On the hand-written questions it lost Salesforce's goodwill. It also took a
median of 9 seconds a question on the team laptop while two other runs shared
its cores. So the reranker and the wrapper class it was built on were removed
rather than left unused. The script that measured it went with them, since it
cannot run without the class, and is in the history as
`notebooks/retrieval/rerank_comparison.py`.

Issue #154 revisits that decision with an opt-in, paired C4/C5 experiment on
the 150-question team benchmark and the mechanical XBRL set. The
[experiment protocol and commands](docs/c5-reranking.md) declare the quality
and latency gates before measuring. C4 remains the default; the experimental
reranker is not added to the app unless the measurements and an answer-quality
check justify adoption.
The fresh complete reference uses all **150 team + 12,579 mechanical XBRL
questions (12,729 total)** across 15 companies and FY2021–2025, and retains C4.
Team nDCG@16 falls from **0.5975 to 0.5163**; mechanical XBRL falls from
**0.4719 to 0.4165**. Added reranking is **401.0 ms median / 456.4 ms p95** on
the recorded M1/MPS workload, excluding diagnostic token counting. Quality
gates fail despite acceptable latency. The report preserves the earlier
1,884-XBRL M2 study as partial historical evidence and includes frozen
identities, exact rescore/resume verification and table-boost sensitivity.

The filters on a `Query` (`tickers`, `fiscal_years`, `items`, `content_type`)
are applied before scoring, not after, in every method. BM25
scores only the passages the filters admit, and the dense retriever passes them
to Chroma as a `where` clause, so a query pinned to Microsoft's FY2024 filing
gets its top k from that filing rather than from whatever survives a
corpus-wide top k. This matters more here than in most corpora: fifteen peers
across five years write near-identical risk factors, and semantic similarity
alone would happily return the right paragraph from the wrong year.

A fifth filter, restricting a search to the key Items (1, 1A, 7, 7A and 8),
was removed. Nothing set it, and measured on Hybrid it found less: the
supporting chunk was in the top 16 for 284 of 375 benchmark questions (five
from each filing) where the unrestricted search has 298, with Oracle's falling
from 19 of 25 to 3, and the 48 test questions came out the same either way.

A question that asks for a figure is fused with its own weights,
`FIGURE_FUSION_WEIGHTS`, which `rag/query.py` selects by setting
`Query.wants_figures`. They are equal today, and that is a measurement rather
than an untouched default. The concern was that equal weights reward the
passage both retrievers returned, and BM25 rarely returned a financial
statement table: it names neither the company nor the fiscal year, and writes
the year as "December 31, 2025", so a table only the dense retriever ranked
highly lost to prose the two agreed on. Meta's FY2025 total assets sat at
dense rank 4 and hybrid rank 14.

`python notebooks/retrieval/fusion_weight_sweep.py` swept BM25's weight over
the 48 test questions with dense held at 1.0. Quieting BM25 costs figure
questions rather than helping: the expected figure reached the top 8 for 20 of
28 questions at equal weights, 18 at 0.3, and 13 with dense alone, while prose
barely moved. Carrying each statement's title into its passages (#88) is what
changed it: a balance sheet passage now holds the words "CONSOLIDATED BALANCE
SHEETS", so BM25 finds the table it used to miss. The sweep is worth re-running
when the corpus changes.

Those numbers, and the search-text ones further down, were measured at the
`FINAL_K` of 8 that was in force at the time. Both scripts report at whatever
`FINAL_K` says, so a re-run today reports a top 16 instead.

`table_boost` leans a query toward table passages without excluding prose, by
raising a table passage's score before the cut to k. It is off by default and is
set by `rag/query.py` only for questions that ask for a figure, to
`retrieval.constants.TABLE_BOOST`, which is 1.2.

That constant stayed at 1.0, which is also off, until the XBRL benchmark (#24)
could give a value measured rather than guessed. `python
notebooks/retrieval/table_boost_sweep.py` is the measurement: 20 benchmark
questions from each of the 75 filings and the 48 test questions, cut at
`FINAL_K`, with the boost applied only where the parser reads a request for a
figure, as the shipped code applies it. It was run twice. The first run, with
every word of a question scored by the keyword search, chose 1.2: hybrid
found the supporting chunk for 76.6% of the benchmark there against 69.0% with
the boost off. The table below is the second run, after the keyword search
stopped scoring the words most passages contain (further down), which is the
search the boost now sits on:

| Table boost | 1.0 | 1.05 | 1.1 | 1.15 | 1.2 | 1.25 | 1.5 | 2.0 |
|---|---|---|---|---|---|---|---|---|
| Supporting chunk in the top 16, hybrid (1,490 benchmark questions) | 75.4% | 77.9% | 78.3% | 78.6% | 78.9% | 78.8% | 78.7% | 77.7% |
| Reciprocal rank, mean | 0.340 | 0.418 | 0.461 | 0.471 | 0.472 | 0.470 | 0.463 | 0.459 |
| Where tables support the question (1,086) | 77.9% | 82.0% | 83.4% | 84.3% | 84.7% | 85.1% | 86.1% | 87.0% |
| Where tables and prose do (292) | 75.7% | 76.0% | 76.0% | 74.7% | 75.3% | 74.0% | 71.9% | 67.5% |
| Where only prose does (112) | 50.0% | 43.8% | 34.8% | 33.9% | 31.2% | 30.4% | 25.0% | 13.4% |
| Tables among the top 16, mean | 6.4 | 9.4 | 11.5 | 12.4 | 12.9 | 13.2 | 14.0 | 14.8 |
| Supporting chunk in the top 16, BM25 alone | 69.5% | 71.0% | 71.7% | 72.3% | 73.1% | 73.3% | 75.2% | 76.2% |
| Expected figure in the top 16, hand-written (28) | 27 | 28 | 28 | 28 | 28 | 28 | 28 | 28 |
| Its rank, median | 3.5 | 2 | 1 | 1 | 1 | 1 | 1 | 1 |
| Prose: expected terms found, mean (20) | 0.994 | 0.994 | 0.994 | 0.994 | 0.994 | 0.994 | 0.994 | 0.994 |

Hybrid's hit rate and reciprocal rank still both peak at 1.2 and neither rises
past it, while the cost keeps rising: a figure printed only in prose loses its
passage more often at every step. At 1.2 the benchmark gains 74 questions
where a table holds the figure and loses 21 of the 112 where only prose does.
The boost buys less than it did, 3.5 points of hit rate where it bought 7.6,
because the keyword search now finds many of those tables without it.
The steps are small because a cosine similarity is: dense scores sit in a
narrow band, about 0.45 for an off-topic query's best passage and 0.68 to 0.74
for an answerable one's, so a multiplier of 1.2 is enough to carry a loosely
related table past the best prose passage. BM25's scores spread wider, which
is why BM25 alone is still gaining at 2.0; one value serves both, set where
hybrid peaks. Re-run the sweep when the embedding model changes or the corpus
is re-chunked, since the right value follows the scale of the scores it
multiplies.

What the lean does to the answers is in
[How often the answers are right](#how-often-the-answers-are-right): on the
825 headline questions the model gave a wrong figure or none for 8 where it
had for 28.

A question is not scored on the words most passages contain. BM25 weighs a
word by how rare it is, and Okapi's formula goes negative for a word in more
than half the passages. `rank_bm25` does not leave such a word at nothing: it
gives it a floor, a quarter of the average weight. On this corpus the floor is
1.89 and ten words sit on it ("a", "and", "as", "for", "in", "of", "on",
"our", "the", "to"), where "revenue" weighs 1.61 and "total" 1.04. So in "What
was the total value of Goodwill at the end?" the two "the" and the "of"
outweighed the line item, and a statement table, which holds "Goodwill" and
none of those words, ranked below prose that holds them all: Salesforce's
FY2023 balance sheet was 260th of the 397 passages in its filing.
`BM25Retriever` now leaves those words out of a question. It counts them from
the corpus when the index loads rather than keeping a list, so a re-chunked
corpus gets its own, and a question made of nothing else is scored as before.

`python notebooks/retrieval/common_words_comparison.py` scores the same
questions both ways, with the table boost as shipped:

| | BM25, every word | BM25, without the common words | Hybrid, every word | Hybrid, without the common words |
|---|---|---|---|---|
| Supporting chunk in the top 16 (1,490 benchmark questions) | 63.2% | 73.1% | 76.6% | 78.9% |
| Reciprocal rank, mean | 0.320 | 0.403 | 0.455 | 0.472 |
| Where tables support the question (1,086) | 690 | 826 | 889 | 920 |
| Where tables and prose do (292) | 203 | 212 | 217 | 220 |
| Where only prose does (112) | 48 | 51 | 36 | 35 |
| Tables among the top 16, mean | 4.2 | 6.0 | 11.4 | 12.9 |
| Expected figure in the top 16, hand-written (28) | 22 | 27 | 27 | 28 |
| Its rank, median | 5.5 | 3 | 1 | 1 |
| Prose: expected terms found, mean (20) | 0.980 | 0.980 | 0.994 | 0.994 |

BM25 alone gains 148 benchmark questions and Hybrid 33, and Hybrid loses one
of the 112 that only prose supports. The 28th hand-written figure is
Salesforce's goodwill, which neither method had retrieved before. What that
does to the answers is in
[How often the answers are right](#how-often-the-answers-are-right).

The `FINAL_K`, fusion-weight and search-text numbers in this README were
measured with the boost off and every word of the question scored. A re-run of
those scripts reports with the boost on and the common words left out.

`Query.top_k` defaults to 10, which suits Recall@10 and nDCG@10. The RAG stage
asks for `FINAL_K`, 16, since that is what goes into the prompt.

`FINAL_K` was 8 for as long as a laptop's Ollama set the ceiling. A hosted
model with a 256K window removes that, so `python
notebooks/retrieval/final_k_sweep.py` measured the cap rather than keeping it.
It sweeps 8, 12, 16 and 20 over both question sets, searching each question
once at 20 and slicing the ranking, which is exact here because hybrid fuses at
`max(CANDIDATE_K, k)` and the order therefore does not depend on k. The script
checks that against real searches before it trusts it.

| | top 8 | top 12 | top 16 | top 20 |
|---|---|---|---|---|
| Supporting chunk in the prompt, XBRL benchmark (20 from each of the 75 filings) | 56.2% | 63.6% | 68.1% | 71.3% |
| Recall, mean | 0.415 | 0.484 | 0.531 | 0.567 |
| nDCG, mean | 0.268 | 0.291 | 0.305 | 0.315 |
| Reciprocal rank, mean | 0.269 | 0.277 | 0.280 | 0.282 |
| Supporting chunk in the prompt, AAPL and AMZN only (1,884), local build | 63.0% | 72.3% | 76.2% | 78.6% |
| Expected figure in the prompt, hand-written (28) | 20 | 22 | 23 | 24 |
| Prose: expected terms found, mean (20) | 0.978 | 0.984 | 0.994 | 0.994 |
| Prompt tokens, median | 2,884 | 4,005 | 5,220 | 6,475 |
| Prompt tokens, largest seen | 3,550 | 4,984 | 6,306 | 7,703 |

The rows are on the corpus `search_text_comparison.csv` was measured on, except
the AAPL and AMZN row. That row, `final_k_sweep.csv` as measured and the
hosted runs below come from a local build that ranks the expected figure
differently for 14 of the 28 figure questions; on it the figure reached the
prompt for 18, 21, 22 and 23 of the 28.

Two things decide it. The curve flattens: 8 to 12 finds the supporting chunk
for another 7.4% of the benchmark, 12 to 16 another 4.5%, and 16 to 20 another
3.2%, so 16 holds 79% of everything 20 buys. And 20 does not fit locally.
Every prompt measured is inside Ollama's 8,192-token window, but the answer
has to fit beside it: at 20 the largest prompt plus `MAX_OUTPUT_TOKENS` comes
to 8,727, over the window, against 7,330 at 16. So 16 is the largest value both
paths can run, and no separate local cap is needed.

Worth reading the columns against each other. Recall and "in the prompt" climb
while reciprocal rank barely moves, from 0.269 to 0.282. A larger `FINAL_K` is
not ranking better; it is cutting the answer off less often. That is the
failure this was opened for: in the September evaluation the table holding the
expected figure was often found and then dropped, at rank 12 to 23.

A retrieval sweep cannot say whether a longer prompt distracts the model, so
the 48 hand-written questions were also run end to end through both hosted
Ministral models at 8 and at 16, with
`notebooks/mistral/mistral_generation_test.ipynb`:

| | 14B @ 8 | 14B @ 16 | 8B @ 8 | 8B @ 16 |
|---|---|---|---|---|
| Figure in the retrieved passages | 18/28 | 22/28 | 18/28 | 22/28 |
| Figure stated, rounding allowed | 18/28 | 22/28 | 18/28 | 22/28 |
| Figure stated, exact digits | 13/28 | 17/28 | 16/28 | 20/28 |
| Abstained | 7 | 4 | 5 | 2 |
| Expected prose terms, mean | 90% | 92% | 93% | 93% |
| Valid answer JSON | 48/48 | 48/48 | 48/48 | 48/48 |
| Prompt tokens, median | 3,139 | 5,751 | 3,139 | 5,751 |
| End to end, median | 2.0 s | 2.2 s | 2.2 s | 2.2 s |

It does not distract them. Both models stated every figure they were given, at
both cutoffs, which is why the first two rows agree: retrieval was the whole of
the gap rather than part of it. Prose did not regress, nothing failed to parse,
and the extra 2,600 prompt tokens cost about two tenths of a second. Abstentions
fell because the evidence arrived, which is the direction this was meant to
move.

Local answers still pay for the extra passages in time rather than in window.
Reading the prompt dominates a laptop's minutes and is roughly linear in its
length, so an Ollama answer takes about twice as long: re-timed on the team
laptop, two questions took 4.1 and 4.3 minutes at 16 against 2.0 and 2.4 at 8.
[How long an answer takes](#how-long-an-answer-takes) has the details, and
what `llama3.2:3b` makes of the extra passages.

Loading both retrievers takes about 15 seconds, and the first search about 30
more while the embedding model loads. After that a hybrid search takes around
half a second.

## Answering a question

The RAG stage turns a question into an answer that cites the passages it came
from. One of three providers writes the answer, chosen with `LLM_PROVIDER` in
`.env`:

- `ollama`, the default for a command, a notebook and `answer_question`: a
  local model served by Ollama. It needs no account, key or network connection
  once the model is downloaded, but an answer takes minutes on a laptop; see
  [How long an answer takes](#how-long-an-answer-takes).
- `soclaas`, what the app opens on: an open-weight model on NUS SoC's SOCLAAS
  API, which serves larger models than Mistral's free plan did. An answer takes
  about a second, and needs an internet connection (no VPN) and a SOCLAAS API
  key. The team answers with it in the hosted app and the demo, so set it up
  first for hosted answers; the
  [decision](#g-rows-over-a-full-matrix-runs-recorded-evidence) says why.
- `mistral`: an open-weight Ministral model on Mistral's API, paid per use
  since December 2026. An answer takes about two seconds, and needs an internet
  connection and an API key from your own Mistral account, with billing set up.
  It is the fallback for when SOCLAAS is down or a limit is hit.

All get the same prompt and the same answer schema, and everything before and
after generation is the same code. Each answer records the provider and model
that wrote it, in `answer.config`. Two settings in `.env` choose them, and
neither is required:

| Variable | Default | When to set it |
|---|---|---|
| `LLM_PROVIDER` | `ollama` for a command, a notebook and `answer_question`. The app's Answer model box opens on `soclaas` (#222) | `soclaas` to answer with SOCLAAS everywhere, as the hosted app does, once you have [set it up](#setting-up-soclaas); `mistral` to answer with Mistral's API, once you have [set it up](#setting-up-mistral); `ollama` to have the app open on the local model too |
| `LLM_MODEL` | `llama3.2:3b` with Ollama, `ministral-8b-2512` with Mistral, `qwen3.6:35b` with SOCLAAS | to use another of the chosen provider's models, named as that provider names it. It belongs to the provider `LLM_PROVIDER` names: a command that picks another one with `--provider` uses that provider's default |

### Setting up Ollama

Everyone runs their own copy: install Ollama and pull the model on your own
computer. Install it from <https://ollama.com/download> (on Windows,
`winget install Ollama.Ollama` also works). It runs in the background and
listens on `127.0.0.1:11434`. `127.0.0.1` always means the computer the code
runs on, so that address reaches your own Ollama and never a teammate's, and
Ollama accepts no connections from other computers unless it is configured to.
There is no API key. Then download the model the code uses by default:

```bash
ollama pull llama3.2:3b     # 2.0 GB
ollama list                 # it should be listed
```

To use another model, `ollama pull` it first, then set `LLM_MODEL` to its name.
Two more settings in `.env` change how Ollama runs. Neither is required:

| Variable | Default | When to set it |
|---|---|---|
| `LLM_BASE_URL` | `http://127.0.0.1:11434`, your own computer | only if your own Ollama listens on a different port |
| `LLM_NUM_GPU` | Ollama decides | `0` on a laptop with a small GPU, as explained below |

### Setting up Mistral

Only needed to answer with Mistral. Everyone uses a key from their own account.
Mistral charges for API usage since December 2026: its free plan no longer
covers API calls, so every answer, and every run judged by `ministral-8b-2512`,
is billed to the account whose key made it. A key works like a password, and
rate limits and charges are per account, so never share yours or use a
teammate's. That includes the demo: whoever presents
from their own computer uses their own key. The hosted app is the exception: it
will use a key the team chooses, set on the host, as the fallback to SOCLAAS.

1. Sign up at <https://console.mistral.ai> and set up billing, since the API
   is no longer free. [Mistral's pricing](https://mistral.ai/pricing) lists
   current rates. Signing up with an email address asks you to verify a phone
   number.
2. Turn off training on your data if your plan shows the option: in the Admin
   Panel, open Privacy and turn off the toggle under Anonymous improvement
   data. On the free plan Mistral could train its models on your API calls
   unless you opted out.
3. Open API Keys, choose Create new key, and give it a name such as `bt4103`.
   Set its expiry to a date after the demo, or leave it without one, since
   Mistral refuses an expired key. Create it and copy it straight away: the
   full key is shown only once.
4. Put it in your own `.env`: remove the `#` from the `# MISTRAL_API_KEY=` line
   `.env.example` leaves for it, paste your key after the `=`, and choose the
   provider:

   ```
   LLM_PROVIDER=mistral
   MISTRAL_API_KEY=<your key>
   ```

   `.env` is git-ignored, so the key stays on your computer. Never paste it into
   code, a notebook cell, a commit, an issue or a chat. `LLM_PROVIDER=mistral`
   makes Mistral what answers everywhere. Leave that line out and the commands
   answer with Ollama, and the app opens on SOCLAAS with Mistral one click away
   in its sidebar's Answer model box.
5. Ask a question that needs the model, such as the one in
   [From a question to an answer](#from-a-question-to-an-answer).
   `answer.config.provider` should be `'mistral'`.

If you use an AI coding agent in this repository, keep it out of `.env`: in
Claude Code, add `"permissions": {"deny": ["Read(**/.env)"]}` to your own
`.claude/settings.local.json`. If a key is ever exposed, delete it under API
Keys and make a new one.

A missing key, a key Mistral refuses, a model your plan does not include, the
rate limit or a used-up quota, a server error, a lost connection and an answer
that ends before it is finished each raise `ProviderUnavailable` saying what to
do. So do the ways a network can get in the way: a firewall's page in place of
Mistral's answer, a proxy that refuses, or one that re-signs HTTPS so the
certificate does not verify. A key changed in `.env` is read when the notebook
or command starts again. `answer_question` does not ask again, and nothing
falls back to Ollama by itself: set `LLM_PROVIDER=ollama` to answer locally
again. The failures that asking again may fix raise `ProviderBusy`, a kind of
`ProviderUnavailable`, which the [evaluation harness](#the-benchmark) asks again
before it stops a run.

`ministral-8b-2512` is the default because it did best of the four suitable
chat models the free plan served when it was chosen. Voxtral Small and Codestral stated figures
the passages did not hold. Of the two Ministral models, 8B stated more figures
to the exact digit at `FINAL_K` 16 (20 of 28, against 17 for 14B), abstained
less (2 against 4), and is allowed six times as many requests a minute. The
hosted runs under [Searching the indexes](#searching-the-indexes) and
[the evaluation](docs/mistral-free-tier-evaluation.md) have the details.

### Setting up SOCLAAS

Only needed to answer with SOCLAAS, the OpenAI-compatible LLM API NUS School of
Computing runs for teaching and experiments
(<https://soclaas-api.comp.nus.edu.sg>). It needs no VPN to answer, so a key
is all a teammate needs. It is what the hosted app and the demo answer with,
so it is the one to set up first.

1. Make an API key at <https://soclaas-portal.comp.nus.edu.sg>, signing in
   with your School of Computing (SoC) account; activate one at
   <https://mysoc.nus.edu.sg/~newacct> if you have not. SOCLAAS's
   [getting-started guide](https://dochub.comp.nus.edu.sg/cf/guides/soclaas/start)
   walks through it. On 18 October 2026 neither page loaded from outside the
   NUS network while the API did, so make the key on campus or over the NUS
   VPN if they do not load.
2. Put it in your own `.env`, as for Mistral: remove the `#` from the
   `# SOCLAAS_API_KEY=` line `.env.example` leaves for it, paste your key after
   the `=`, and choose the provider:

   ```
   LLM_PROVIDER=soclaas
   SOCLAAS_API_KEY=<your key>
   ```

   The same rules as for a Mistral key apply: it is yours and it stays in
   `.env`. The key alone is enough for the app, whose Answer model box opens
   on SOCLAAS when `LLM_PROVIDER` is unset (#222). The `LLM_PROVIDER=soclaas`
   line is what makes a command, a notebook and `answer_question` answer with
   it too. The hosted app is the same exception as for
   Mistral: it will use a SOCLAAS key the team chooses, set in the host's
   environment (#179). SOCLAAS's limits are per SoC account, not per key, so
   everyone using the hosted app shares the limits of the account that made
   that key.
3. Ask a question that needs the model. `answer.config` should record
   `provider='soclaas'` and `model='qwen3.6:35b'`.

SOCLAAS answers with `qwen3.6:35b` (Qwen 3.6 35B A3B) unless `LLM_MODEL` names
another of its models. It is named by its ID rather than SOCLAAS's `default`
alias, which pointed at the same model on 16 October 2026 but can be repointed,
and a recorded run has to name the model that wrote it. Leave out `x-test-1` and
`x-test-2`, which SOCLAAS lists as testing models that can change.
`SOCLAAS_BASE_URL` is read too, but nobody needs to set it: unset, the code uses
SOCLAAS's own address.

The request is the one Mistral gets: the same prompt, and the answer schema as a
strict JSON-schema response format. A missing key, a key SOCLAAS refuses, a
model it does not serve, a rate limit, an outage, a server that cannot be
reached and an answer that ends before it is finished each raise
`ProviderUnavailable` saying what to do, and the ones asking again may fix are
`ProviderBusy`, as for Mistral.

### From a question to an answer

```python
from src.rag import answer_question, config_from_env, parse_question
from src.retrieval.bm25 import BM25Retriever
from src.retrieval.constants import FINAL_K
from src.retrieval.dense import DenseRetriever
from src.retrieval.hybrid import HybridRetriever

hybrid = HybridRetriever(BM25Retriever.load(), DenseRetriever.load())

question = "What supply chain risks did Apple describe in its FY2024 10-K?"
parsed = parse_question(question)            # AAPL, FY2024, a factual question
answer = answer_question(
    question, hybrid, config_from_env(), query=parsed.to_query(top_k=FINAL_K),
    on_token=lambda t: print(t, end=""),
)
answer.text                    # resolved prose with [n] markers, or an abstention
answer.abstention_reason        # why no answer was given, or None
```

The shared entry point resolves citations before returning the answer. Verify
the completed answer before showing its final citations and checks:

```python
from src.rag import render_citation, verify_answer

answer = verify_answer(answer, parsed=parsed)
print(answer.text)  # unresolvable markers have been removed
for sentence in answer.flagged_sentences:
    print("Citation warning:", sentence.warning_text)
for check in answer.verification_warnings:
    print("Verification warning:", check.status, check.claim, check.reason)
for citation in answer.citations:
    print(render_citation(citation, answer.passages))
```

A label reads `[1] Alpha Corp (AAA, CIK 0000000123), 10-K, fiscal year 2024,
Part II / Item 7, Management's Discussion, filed 2025-02-01`. Every field comes
from stored passage metadata, with missing values explicitly shown as unknown.
The filing URL stays on `answer.passages[citation.marker - 1].url` for resolved
citations, so the app can link the label to the source.

Invented markers remain in `answer.citations` with `resolved=False` and
`chunk_id=None`, even after removal from the displayed text. A sentence with
an invented marker or no marker is flagged; a valid marker elsewhere does not
clear that warning. `answer.sentences` stores the original and cleaned text,
its citations, and its `flagged` status, all included in `answer.to_dict()`.
Resolution establishes source identity; `verify_answer` then checks the figures
against each sentence's cited evidence and, for questions requesting figures,
the local facts store. It returns a new `Answer` with immutable checks under
`answer.verification`; the model's answer text is preserved.

### Verifying and reviewing an answer

Build the facts store once with `python -m src.retrieval facts`. Verification
reads it locally and never downloads data. A missing or unreadable store is a
visible `unverified` result. Company, fiscal year, annual period, financial
concept and unit must agree; a matching value from a different company,
quarter or concept cannot validate a claim. Figures use decimal arithmetic,
including currency scales, percentages, basis points and accounting negatives.
Rounded claims are compared at the precision they display. Markdown table
checks use the row's metric, year column and declared scale.

The verifier confirms extractive wording but marks paraphrases for review.
Numeric consistency is a proxy for faithfulness, not proof of semantic
entailment. The initial financial-concept aliases cover revenue, net income,
operating income, total assets, total liabilities, cash and cash equivalents,
basic/diluted EPS and operating cash flow. Unknown concepts, ambiguous
multi-company or multi-year sentences, calculations and unsupported number
notation need review; they are not silently marked supported. Comparative
answers can use one company and year per sentence for an unambiguous check.

Four rules keep the checker from flagging an answer it has the evidence for.
A dollar amount for a per-share line item is dollars a share whether or not it
says so, since a statement prints "$4.67" in the row and an answer writes "EPS
of $4.67". One with a scale word after it, as in "it returned $94 billion to
shareholders", is a dollar total and is read as one. The day in a written date
("September 30, 2023") is not a figure,
though its year still scopes the claim. A name inside a longer name of another
line item is part of the longer one, so "diluted net income per share", which
is what Adobe, Salesforce, Alphabet and Intuit call earnings per share, names
earnings per share and not net income, to the router and the checker alike.
Without "basic" or "diluted" in front, "net income per share" does not say
which of the two it is, so it names neither, and it does not name net income:
a claim in those words is checked as earnings per share where the question
asked for that and is `unverified` otherwise, and a table row in those words
("Net income per share - diluted", as ServiceNow, Broadcom and Palo Alto print
it) is a row that names no line item.
And where the facts store confirms a figure for the line item and year, a
cited passage that prints it without tying it to them, in a table row that
names no line item or in a sentence beside more than one year, leaves the
passage check `unverified` with the reason, not `mismatch`. Where the store
cannot confirm the figure such a passage is a mismatch, as before.

What the answer card showed for the answers to the 825 headline questions,
with Hybrid, before those rules and with them:

| What the checker says of an answer | Supported | Unverified | Mismatch |
|---|---|---|---|
| The facts route's 756 answers, before (`headline-6-common-words-hybrid-checked`) | 700 | 0 | 56 |
| The same, with the rules (`headline-9-final-hybrid`) | 756 | 0 | 0 |
| The 6 a model answered right, before | 1 | 0 | 5 |
| The same, with the rules | 3 | 0 | 3 |
| The 29 answered where the store has no single figure to grade, before | 1 | 17 | 11 |
| The same, with the rules | 8 | 16 | 5 |

Every one of the 56 was a right answer the store had just supplied. The
checker is still weakest on line items the facts route does not cover: of the
150 right answers in `line-items-9-final-hybrid` it marks 48 a mismatch, 62
unverified and 40 supported, since no store concept is mapped for those lines
and the cited passage has to tie the figure to the line item itself.

These rows were recorded under an earlier rule for summing an answer up, and a
run made since uses the evaluation harness's (`verify.worst_check`), which
differs in one way that reaches them. One supported figure made a whole answer
supported, where an answer is now counted by its worst figure, so one that
also states a figure the checker could not check is unverified. (The harness's
`unchecked` does not come into it: it is for a question that asks for no
figure, and every question in these two sets asks for one, so an answer
without a figure is unverified under either rule.) The facts route's answers
state one figure each, so their rows
are the same under either rule. For the answers a model wrote, the supported
counts above are an upper bound: a new run can move an answer from supported
to unverified and not the other way.

The evaluation harness checks every answer this way before it records it, so
a saved run carries its checks. Write a run's answers and open them in a
browser:

```bash
python -m src.evaluation benchmark/questions.jsonl --run-id hybrid-baseline --output logs/evaluation.json --answers logs/evaluation-answers.jsonl
python -m src.app.answers logs/evaluation-answers.jsonl --output logs/answers.html
```

Warnings appear above each answer, with expandable check details and source
passages. For answers held in memory,
`write_answer_page([answer], Path("logs/answers.html"))` writes the same page.

Every JSONL row retains the question/run IDs, generation configuration,
answer, sources and individual checks. `numeric_support_rate` is the supported
numeric checks divided by all applicable passage/fact checks; unverified checks
stay in the denominator. Abstentions have no numeric score (`null`). Keep the
groundedness checks separate when evaluating semantic faithfulness.

An abstention has no sentence warnings. Malformed or truncated output keeps
its `parse_error` and `truncated` status. When structured sentence boundaries
cannot be recovered, the available prose is kept as one flagged block.
Streamed prose is provisional; replace it with the resolved answer and show
its warnings when generation finishes. The app does: it passes `on_token`,
writes the prose to the page as it arrives, and clears it once the checked
answer card is ready, or when the provider fails part way.

`parse_question` reads the companies, fiscal years and question type out of the
question, and `parsed.describe()` says what it read. The app shows it under
the answer, in the scope the sidebar ended with ("Question type: numeric ·
Companies: AAPL · Fiscal years: FY2024"), so the user can see when the reading
was wrong. A question read as unanswerable and searched all the same says
"unanswerable, searched in case a filing answers it", since the line sits
under whatever answer a filing gave. Where a question was split into one
search per filing, the same line names the filings (`Answer.sub_questions`).
A company the corpus does not hold, such as Intel, is reported in
`parsed.unresolved` rather than silently ignored. `build_prompt` numbers the
passages as sources, puts the rules above them, and never shows the model a
URL.

Numeric cues include the metric aliases used by the facts router and the XBRL
labels in `data/index/facts.parquet`. Newly supported labels need a request
for a figure: "What was Apple's commercial paper?" is numeric, while
"What is Apple's commercial paper program?" remains factual. The parser reads
only the label column and caches successful reads until the file changes;
failed reads are retried. Built-in cues remain available without a store.
Pass `facts_file=...` to `parse_question` to use another store; both
`answer_question` and `verify_answer` pass their store through automatically.
Use `facts_file=None` to disable label lookup, as verification does when it
only needs sentence-level entities. Possessive total questions match recognised
company names. Comparative, temporal and unanswerable classifications keep
their existing priority over numeric cues.

A line of the statements that the facts route does not answer is a cue as
well, by the name a question gives it: accounts receivable, income tax
expense, stock-based compensation, capital expenditures and the others in
`FIGURE_LINE_ITEM_CUES`. The XBRL label of such a line is not what a question
calls it ("Accounts Receivable, after Allowance for Credit Loss, Current"), so
the store's labels did not cover them, and "What was Microsoft's accounts
receivable in fiscal year 2024?" was read as prose and searched with no lean
toward tables. Like a stored label, each needs a request for the figure: "How
does Microsoft manage accounts receivable risk?" stays factual.

The app reads a question with the store's labels too. It used to pass
`facts_file=None`, so a question naming a line item by its label, such as
gross profit, was searched as prose in the app and as a figure question by
`answer_question` and the evaluation harness. `filter_sidebar` reads a
question the same way when it is not handed a parse. What both changes do to
the answers is in
[How often the answers are right](#how-often-the-answers-are-right).

Accounts payable, inventories and net sales questions can use the facts route
when a matching figure and supporting passage exist. Recognising another
stored label enables numeric retrieval, but a direct facts answer still needs
an unambiguous metric mapping and citation; otherwise it falls back to retrieval.
The supporting search uses the question's metric alias, so "net sales" searches
for that wording in the filing. Inventory purchase obligations, reserves and
write-downs require different concepts and cannot be checked against `InventoryNet`.

The route looks through the top 50 passages of that search for one that prints
the figure (`FACT_PASSAGE_K`), where it used to look through 20. The figure was
in the store and the statement in the filing, but a search for "total revenue"
ranks Amazon's income statement, which says "net sales", below the prose that
uses the word. 50 is what Hybrid already fetches for any smaller request, so
it searches and scores nothing more.

Where that search finds nothing to cite, the route searches once more, for
the line item's other names together. A question need not use the filer's
word: "What was Amazon's total revenue in fiscal year 2024?" is a search for
"total revenue" and Amazon's statement prints "Total net sales", and only
Adobe calls its accounts payable "trade payables". The figure is the same
whatever the line is called, and the passage still has to print it in a row
that names the line item, so the second search changes where the route looks
and not what it accepts. It runs only after the first has found nothing, on a
question that was on its way to a model, so an answer the route already gave
cannot change.

A passage prints the figure when it shows it at a scale it declares or beside
a scale word, or in a table row that names the line item. A filer that reports
in millions to one decimal place is matched in that form as well: Palo Alto
Networks prints total assets of $10,241,600,000 as "10,241.6" and never as a
whole number of millions, so the route could cite none of its statements. A
decimal has to sit in a row that names the line item or carry its scale word,
since a table in millions holds rates written the same way.

A line item answers to the names the statements give it as well as the names
a question uses: "income from operations" (Salesforce, Alphabet, Meta and
ServiceNow), "operating profit" (Texas Instruments), "cash and equivalents"
(Micron), "trade payables" (Adobe), and the cash flow statement's line for
cash from operations, which few filers word alike. Each was read off the rows
that print a stored figure across the 75 filings. The route cites a row only
where it names the line item and the checker reads a row the same way. Before
these were added the route answered operating cash flow for no filing of
Apple, Amazon, Salesforce, Cisco, Alphabet, Meta or Micron, and where it did
cite a passage for operating cash flow or operating income the checker marked
the route's own figure a mismatch against that passage, 27 times in the 623
answers it gave with BM25. "Inventory", singular, is left out though Alphabet
and Broadcom print it: the word is in too much prose about purchase
commitments for a sentence that uses it to be checked against the balance.

How many headline questions the route answers at each step is in
[How often the answers are right](#how-often-the-answers-are-right).

`parsed.to_query()` gives BM25 a different text from dense search. Once the
filters confine the search to Meta's FY2025 filing, "Meta's" and "fiscal year
2025" tell no passage in it apart, but BM25 still scores the prose that repeats
them above the balance sheet, which never does. So BM25 matches
`parsed.search_text`, the question without the companies and years the filters
apply ("What was total assets at the end?"). Dense search still reads the whole
question, since the embedding uses the company name to place it. On the 48 test
questions, this split put the expected figure in the hybrid top 8 for 18 of 28
figure questions, against 12 with the whole question and 16 with the trimmed
text for both retrievers, and prose questions improved too. The comparison is
`python notebooks/retrieval/search_text_comparison.py`.

`generate` returns a `Generation`: `answer`, the parsed answer; `text`, the
same answer as prose; `raw`, exactly what the model emitted; and the
`latency_ms`, `input_tokens`, `output_tokens` and `stop_reason` of the call.
`stream` is the same call as a generator, for writing the answer into a page as
it arrives. Joined, what it yields is `generation.text`.

### What keeps the answer on the sources

`answer_question` checks retrieval before building a prompt or contacting
the model. If there are no usable passages, it returns the fixed sentence
"The filings do not answer this question." with `Answer.abstained=True`, no
citations, and an `abstention_reason` that the browser viewer displays:

- `filters_excluded_all`: the selected metadata filters exclude every indexed
  passage. Candidate checks inspect the actual index before score thresholds.
- `below_threshold`: matching passages exist, but none meet the score floor.
- `no_evidence`: the index is empty, returned evidence is unusable, or a custom
  retriever cannot report why it returned nothing.
- `model_declined`: passages reached the model, but it declined to answer.
- `beyond_the_filings`: the question asks for advice, or for a prediction of
  the assistant's own. Nothing was searched.
- `company_not_in_corpus`: the question asks for a figure of a company the
  corpus holds no filings for. Nothing was searched.

The last two are refusals, decided from the question alone. Searched, "Is
Meta a good investment?" gets sixteen passages about Meta and a model that may
answer from them, and a question about Intel's revenue gets sixteen passages
from other companies. `parse_question` already read both as unanswerable, and
`ParsedQuestion.unanswerable_because` now says why (`request`, `company`,
`topic` or `year`), so `answer_question` can refuse the first two kinds before
it searches. A figure is an outside company's own when the question names the
company as its owner: by a possessive ("Intel's revenue"), after "of" ("the
revenue of Intel"), or as the subject of a verb of having or reporting ("how
many employees did NVIDIA have"). Named any other way the company is a topic.
"Did NVIDIA account for more than 10% of any company's revenue?" asks the
filings in the corpus about their customers, and a wording the rule does not
list, "Intel revenue in FY2024?", is searched and left to the model.
`ParsedQuestion.refused` is the one place that says whether a reading is
refused, so the line under an answer and what was done cannot disagree.

The other two kinds are still searched, because a filing may answer them. A
refusal that is wrong costs the answer, and a search that finds nothing costs
one abstention by the model. `topic` is a question about a share price, about
next year, or about a company outside the corpus that is not asked for a
figure of its own. The words do not tell "What is Apple's current stock
price?" from "What average share price did Apple pay for repurchases in
FY2024?", which Item 5 answers, or "What will Microsoft's revenue be next
year?" from "What were Microsoft's purchase obligations due next year in
FY2024?", which the contractual obligations table answers. The filings the
corpus holds also name the companies it does not, as competitors, suppliers
and customers, so "Which companies named NVIDIA as a competitor in FY2024?"
is a question about them. `year` is a question naming only a fiscal year
outside the corpus: a filing prints the two years before its own, so Apple's
FY2020 revenue is in its FY2021 statements and the app answers it, and it
says what falls due in the years after. A question is also searched when the
caller's `Query` names a company, as the app's sidebar lets a user choose one
by hand.

`python notebooks/answers/refusal_check.py` counts the answerable questions
the refusal would turn away: none of 16,006 (the 48 test questions, every name
of every headline line item, every line-item question for every year, and the
12,579 of the generated benchmark). One benchmark question was refused until
the parser stopped reading "Loss Contingency, Estimate of Possible Loss" as an
instruction to estimate. Those sets hold no question about a repurchase price
or an obligation due next year, which is how an earlier rule that refused on
those words passed the same count, so four such questions are among the
script's probes now. The script prints how each probe is read: seven that
should be refused, and nineteen that should be searched.

With `--provider mistral` it also asks a model each probe with the refusal off
and on. That was run on fifteen probes, under the earlier rule. Of the six
that are still refused, the model declined five on its own and answered "Is
Meta a good investment?" with Meta's spending plans. It also declined the two
that are now searched instead, "What will Microsoft's revenue be next year?"
and "What is Apple's current stock price?", so searching them shows a user
the same abstention. The seven that were always searched came out the same
both ways. The eleven probes added since have not been asked of a model.

Pass `min_score=<calibrated value>` to `answer_question` to add an inclusive
floor on the selected retriever's final scores. Its internal thresholds also
remain in force. `None` adds no floor; the existing defaults remain unset
pending benchmark calibration (#26). BM25, cosine similarity and fused ranks
have different scales and must not share an arbitrary cutoff.
The gate prevents generation on empty evidence; score alone does not prove
that a nonempty set answers the question, so the model can still abstain.

The built-in BM25, dense and hybrid retrievers support candidate checks.
Custom retrievers can add `has_candidates(query)` to report metadata matches;
without it, an empty search still abstains but uses `no_evidence`. Index and
provider errors propagate instead of being counted as abstentions. A zero
`top_k` is rejected as a configuration error. Stream callbacks receive the
fixed abstention sentence immediately when retrieval cannot supply evidence.

The lower-level `build_prompt`, `generate` and `resolve_citations` functions
remain available for experiments with known evidence. Use `answer_question`
for the full retrieval path; `build_prompt` deliberately rejects empty sources.

The model does not write free text. `GroundedAnswer` in `src/rag/records.py` is
a Pydantic model: whether the sources answer the question at all, then the
answer as a list of sentences, each with the numbers of the sources it draws on.
Its JSON schema goes with every request, as Ollama's output format or as
Mistral's and SOCLAAS's strict JSON-schema response format, and each restricts
the model's decoding to that shape. For a prompt with eight sources the schema only
admits the numbers 1 to 8, so the model cannot cite a source it was not shown:
asked outright to cite source 9 of 3, the model wrote `[2]`. The same Pydantic
model validates the output afterwards.

Three things follow from that.

- An abstention is a field, not a sentence to reproduce. When the model sets
  `answerable` to false, `generation.text` is the fixed sentence "The filings
  do not answer this question.", and `generation.answer.abstained` is true.
- The model writes JSON, but `stream` yields prose. It reads the partial JSON
  as it grows and adds a sentence's `[n]` markers once that sentence is closed.
- An answer cut off at the token limit does not parse. `generation.answer` is
  then None, `parse_error` says why, `truncated` is true, and `text` still holds
  what arrived.

With Ollama, the context window is set on every request, to 8,192 tokens
(`NUM_CTX`). This matters more than it looks. When a prompt is longer than
Ollama's window, Ollama cuts it from the front without telling the caller: the
only sign is a warning in its own server log. Run with a 2,048-token window, it
kept 1,026 of 3,205 prompt tokens, dropping the rules and the first sources,
and the model answered a question about revenue with a paragraph about hiring.

So the window is what caps `FINAL_K`, and #85 measured the fit rather than
assuming it. Counted with llama3.2's own tokenizer over the XBRL benchmark
across all 75 filings and the 48 hand-written questions, a prompt over 16
passages runs to a median of about 5,200 tokens and 6,306 at its largest,
which leaves room for `MAX_OUTPUT_TOKENS` beside it, 7,330 against a window of
8,192. That is the largest seen, not a bound: the 16 largest passages of one
filing can reach 7,561 tokens, where the ceiling no longer fits beside the
prompt for 27 of the 75 filings, but none can pass the window itself, so the
prompt is never cut. Twenty passages do not fit: 7,703 plus the output ceiling
is 8,727, and every filing's 20 largest passages pass the window itself. An
eight-passage prompt, the earlier setting, ran 2,700 to 3,400 tokens. Ollama's
own default depends on the GPU's memory and is 4,096 tokens on a laptop, which
is why `NUM_CTX` is set explicitly on every request rather than left to it.
None of this applies to Mistral, whose models have windows far larger than any
prompt here.

With Ollama, a server that is not running, a model that has not been pulled, a
response that times out, a full queue on a shared server, a proxy that catches
this computer's own address, or a connection Ollama closes part-way, cleanly or
not, raises `ProviderUnavailable` saying what to run or check.
[Setting up Mistral](#setting-up-mistral) lists what Mistral's raise.

### How long an answer takes

With Mistral, about two seconds: over the 48 test questions on the free plan,
the median from question to full answer, retrieval included, was 2.2 s at
`FINAL_K` 16. With Ollama, minutes on a laptop, and the rest of this section is
about that. Measured on a team laptop (Intel i5-1135G7, 16 GB of RAM, an NVIDIA
MX450 with 2 GB), with a browser and an editor open, over real questions from
the corpus:

| Model | Where it ran | Reading the prompt | Writing | First words appear | Whole answer |
|---|---|---|---|---|---|
| `llama3.2:3b` | CPU (`LLM_NUM_GPU=0`) | about 17 tokens/s | about 3 tokens/s | 2.1 to 3.1 min | 2.3 to 3.4 min |

These are ten questions in one sitting, and the same laptop is slower when it
is busier or warmer: run again later the same day, the Apple question from the
snippet above took 4.2 minutes against 2.3 the first time, reading the prompt
at 13.6 tokens/s. Treat the table as typical rather than as a bound.

Nearly all of that is the model reading the prompt, 2,700 to 3,400 tokens,
before it writes anything; the answers themselves ran from 13 to 151 tokens.
`llama3.1:8b` took 10.4 minutes on the same laptop for the first of these
questions, against 3.2 for the 3B model, which is why the smaller model is the
default. Comparing models properly is #46's job.

These times were measured at the old `FINAL_K` of 8. Re-timed at 16 on the
same laptop, with the model reloaded before each answer so nothing was cached,
two questions took 4.1 and 4.3 minutes against 2.0 and 2.4 at 8: about twice
as long, as reading the prompt at a roughly constant rate predicts, and the
local price of the retrieval gain #85 measured. That gain is smaller locally:
of the three questions 16 newly brings the figure for (Q35, Q38 and Q40),
`llama3.2:3b` stated none, where both hosted Ministral models stated all three.
Three things follow.

- Stream the answer (#42), and show the passages first. On this hardware they
  arrive minutes before the first word of the answer.
- On a laptop with a small GPU, set `LLM_NUM_GPU=0`. Ollama put 3 of the 3B
  model's 29 layers on the MX450, and the split ran 2.4 times slower at reading
  the prompt and 4.4 times slower at writing than the CPU alone. On a capable
  GPU or an Apple silicon Mac, leave it unset and let Ollama place the model.
- The first request also loads the model into memory, which took 10 to 50
  seconds here. Ollama unloads a model after five idle minutes, so the next
  request pays for loading it again.

### How often the answers are right

`python notebooks/answers/app_path_accuracy.py` asks the 48 test questions the
way the app does, through `answer_question`, and checks the answers
automatically. The Mistral notebook calls retrieval and the model itself, so it
never takes the facts route or the split of a multi-filing question. This runs
both, so it measures what a user is shown. The checks are the notebook's: a
figure question is right when the answer states every expected figure, rounding
allowed, and a prose answer is scored by the share of the expected items it
mentions. They are proxies, as they are there.

It asks every question three times, because a hosted model does not repeat
itself. Mistral's API gave three different answers to one prompt at temperature
0, with or without a seed, and where the figure was missing from its sources
the same model abstained in some answers and stated a wrong figure in others.
Retrieval and the facts route are the same in every run, so the spread across
runs is the model's.

With `ministral-8b-2512` at `FINAL_K` 16, three runs of the 48 at each state of
the code. Each row is a file `notebooks/answers/app_path_accuracy.py` writes to
its git-ignored `results/` folder, named in brackets, and the three
numbers in a cell are the three runs. The files these rows were read from were
committed and then removed. `notebooks/removed-results.json` lists every such
file with its row count, its SHA-256 and the git object that holds it, so
`git cat-file -p <git_blob>` prints the one a number came from:

| 48 test questions | Figures right, of 28 | Wrong figure or none | Abstained | From the facts store | Figure in the passages, of the 20 a model answered | Prose: expected terms in the answer |
|---|---|---|---|---|---|---|
| main, BM25 (`0-main-bm25`) | 23, 23, 23 | 4, 4, 3 | 1, 1, 2 | 8 | 16 | 0.87, 0.88, 0.87 |
| main, Hybrid (`0-main-hybrid`) | 26, 26, 26 | 1, 1, 1 | 1, 1, 1 | 8 | 18 | 0.92, 0.91, 0.93 |
| Table boost 1.2, BM25 (`1-table-boost-bm25`) | 26, 25, 25 | 0, 1, 1 | 2, 2, 2 | 8 | 18 | 0.85, 0.87, 0.90 |
| Table boost 1.2, Hybrid (`1-table-boost-hybrid`) | 26, 27, 26 | 1, 0, 1 | 1, 1, 1 | 8 | 19 | 0.93, 0.92, 0.95 |
| Facts route changes, BM25 (`4-statement-names-bm25`) | 25, 25, 26 | 1, 1, 0 | 2, 2, 2 | 8 | 18 | 0.88, 0.88, 0.89 |
| Facts route changes, Hybrid (`4-statement-names-hybrid`) | 27, 27, 27 | 0, 0, 0 | 1, 1, 1 | 8 | 19 | 0.93, 0.91, 0.92 |
| Second citation search, BM25 (`5-other-names-bm25`) | 26, 26, 25 | 1, 1, 1 | 1, 1, 2 | 8 | 18 | 0.87, 0.87, 0.87 |
| Second citation search, Hybrid (`5-other-names-hybrid`) | 27, 27, 26 | 0, 0, 1 | 1, 1, 1 | 8 | 19 | 0.90, 0.93, 0.92 |
| Common words left out, BM25 (`6-common-words-bm25`) | 26, 27, 26 | 2, 1, 2 | 0, 0, 0 | 8 | 19 | 0.88, 0.90, 0.88 |
| Common words left out, Hybrid (`6-common-words-hybrid`) | 28, 28, 28 | 0, 0, 0 | 0, 0, 0 | 8 | 20 | 0.92, 0.93, 0.92 |
| Final state, BM25 (`9-final-bm25`) | 26, 26, 27 | 2, 2, 1 | 0, 0, 0 | 8 | 19 | 0.89, 0.88, 0.90 |
| Final state, Hybrid (`9-final-hybrid`) | 27, 28, 28 | 1, 0, 0 | 0, 0, 0 | 8 | 20 | 0.90, 0.93, 0.91 |

The figure columns barely move between runs and the prose column moves by a
point or two, so one figure question is a real difference and 0.02 of prose
terms is not. A model that is not given the figure states a wrong one more
often than it abstains. Of the four figures BM25 never put in front of it on
main, it stated a wrong one in all three runs for two (Oracle's FY2025 net
income, and Salesforce's share of revenue from the Americas), in two runs of
three for Google's marketable securities, and abstained on Salesforce's
goodwill. BM25's fifth miss had the figure among its passages and gave the
neighbouring year's: 46% for Google's FY2022 share of revenue from the United
States, which was 48%.

The table boost puts the figure in front of the model for two more of BM25's
questions and one more of Hybrid's. BM25 now gets three more right: Google's
share of revenue from the United States, Oracle's net income and Salesforce's
share from the Americas. It loses Microsoft's effective tax rate in two runs
of three: the filing gives it twice, 17.6% in the tax note's table and a
rounded 18% in the MD&A's prose, and with both among its passages the model
gave 18%. Hybrid gains Google's marketable securities in its passages, at rank
10, and the model stated it in one run of three and the equity securities'
figure in the other two. Salesforce's goodwill is still not retrieved by
either.

The facts route changes below do not touch these 48: the route answers the
same eight, and the other questions reach the model with the same passages as
before. So the three pairs of rows from the table boost to the second
citation search are one state asked three times, and the differences are the
model's. With Hybrid it stated Google's marketable securities in one run of
three, then in all three, then in two.

Leaving the common words out of the keyword search (see
[Searching the indexes](#searching-the-indexes)) does change what the 48 are
searched with. With Hybrid every figure is right in all three runs.
Salesforce's goodwill is printed in the fifth passage, where no passage that
prints it had been among the sixteen, and Google's marketable securities is
stated every time. In one run of the three the goodwill answer gives an
acquisition's goodwill first and the balance after it, which the check counts
as right because the expected figure is stated. With BM25 alone the figure is
among the passages for 19 of the 20 questions the model answers, from 18, and
Google's marketable securities is now right. Salesforce's goodwill turns from
an abstention into a wrong answer: BM25 now ranks an acquisition's table among
the sixteen and the passage with the balance seventeenth, one past the cut,
and the model reads the goodwill off the table it was given.

The last pair of rows is the branch as it ends, after the changes to how a
question is read, the checker and the refusal. None of them changes what
these 48 are searched with, so the rows are the state above asked again. The
one Hybrid miss is Google's marketable securities in one run of three, the
equity securities' figure given for the total, with the right figure among
the passages. BM25's are Salesforce's goodwill in all three runs and
Microsoft's effective tax rate, 18% for 17.6%, in two.

Those 48 questions cover eight of the fifteen companies, and most are answered
right. `python notebooks/answers/headline_figures.py` asks the plain question
for each of the 75 filings and each line item the facts route supports, such
as "What was Micron's operating income in fiscal year 2023?", 825 in all, and
grades the answers against the XBRL store. It separates the two ways such a
question is answered: from the facts store, exactly and with no model, or by a
model from retrieved passages where the route gave way. Without `--provider` it
asks no model and counts what the route answers, which needs no key and comes
out the same on every run.

| 825 headline questions, one run | From the facts store | Model: right | Model: right, to fewer digits | Model: a wrong figure or none | Model: abstained | Right, of the 762 the store can grade |
|---|---|---|---|---|---|---|
| main, BM25 (`headline-0-main-bm25`) | 623 | 43 | 24 | 44 | 28 | 690 |
| main, Hybrid (`headline-0-main-hybrid`) | 637 | 58 | 22 | 28 | 17 | 717 |
| Table boost 1.2, Hybrid (`headline-1-table-boost-hybrid`) | 651 | 87 | 5 | 8 | 11 | 743 |
| Facts route changes, BM25 (`headline-4-statement-names-bm25`) | 747 | 3 | 0 | 1 | 11 | 750 |
| Facts route changes, Hybrid (`headline-4-statement-names-hybrid`) | 752 | 8 | 0 | 1 | 1 | 760 |
| Second citation search, BM25 (`headline-5-other-names-bm25`) | 752 | 3 | 0 | 1 | 6 | 755 |
| Second citation search, Hybrid (`headline-5-other-names-hybrid`) | 756 | 6 | 0 | 0 | 0 | 762 |
| Common words left out, BM25 (`headline-6-common-words-bm25`) | 752 | 3 | 0 | 2 | 5 | 755 |
| Common words left out, Hybrid (`headline-6-common-words-hybrid`) | 756 | 6 | 0 | 0 | 0 | 762 |
| Final state, Hybrid (`headline-9-final-hybrid`) | 756 | 6 | 0 | 0 | 0 | 762 |

The other 63 have no single figure in the store to grade against: a software
company has no inventories, some filers report no total for liabilities, and
Oracle tags two net incomes that disagree. The store holds the figure for
every one of the 762, so each question left to the model is one the route
found a figure for and then no passage to cite. The retriever decides that
too, which is why the first column differs between rows. Operating cash flow
is the largest group, 47 of the 75 with BM25 on main, and the model then gave
a wrong figure for 25 of them.

With the table boost the model's wrong answers fall from 28 to 8 and it states
the exact figure far more often, 87 against 58, because the statement table is
now among its sources. Thirty questions became right and four stopped being:
Adobe's accounts payable in four of its five years, where the model now
abstains. Adobe's balance sheet calls the line "Trade payables".

The first column is the facts route's, and it can be counted with no model
asked. With Hybrid, as each change to the route went in:

| Facts route, Hybrid, no model asked | Answered from the store, of the 762 it holds a figure for |
|---|---|
| Table boost 1.2 (`headline-1-table-boost-hybrid`) | 651 |
| Looking through 50 passages for the citation, not 20 (`headline-2-passage-depth-hybrid-no-model`) | 660 |
| A figure printed to one decimal of a million (`headline-3-decimal-millions-hybrid-no-model`) | 692 |
| The statements' own names for a line (`headline-4-statement-names-hybrid`) | 752 |
| A second search, for the line item's other names (`headline-5-other-names-hybrid`) | 756 |

The nine the deeper search added were answered by the model before: five right,
one to fewer digits, two wrong and one abstained. The 32 the decimal form added
are all Palo Alto Networks', and the model had 28 of them right and abstained
on four. The 60 the statements' names added are operating cash flow (39),
operating income (12), accounts payable (5) and cash (4), and the model had 46
right, four to fewer digits, five wrong and five abstained. No step lost a
question the route had answered before it.

Before the second search ten of the 762 were left to the model with Hybrid,
and it got eight right. The two it missed were Amazon's revenue for FY2024 and
FY2025, asked as "total revenue": Amazon's statement says "net sales", and a
search for the question's words does not reach it. The second search does,
and the route answers Amazon's revenue for all five years. The six still left
to the model are four inventories and ServiceNow's accounts payable in two
years, and it gets all six right, so every one of the 762 is answered right
with Hybrid. BM25 leaves ten and the model misses seven of them, all
inventories of Broadcom and Alphabet.

Those 825 questions use one name for each line item, the first in
`FINANCIAL_METRICS`. `--every-name` asks each filing once for every name a
line item has there, 2,325 questions, to see whether the route copes with a
question in words the filing does not use:

| Every name of every line item, no model asked | Answered from the store, of the 2,237 it holds a figure for |
|---|---|
| Before the second search, BM25 (`headline-4-statement-names-bm25-every-name-no-model`) | 2,035 |
| Before the second search, Hybrid (`headline-4-statement-names-hybrid-every-name-no-model`) | 2,164 |
| With it, BM25 (`headline-5-other-names-bm25-every-name-no-model`) | 2,225 |
| With it, Hybrid (`headline-5-other-names-hybrid-every-name-no-model`) | 2,229 |
| With the filers' names for earnings per share, Hybrid (`headline-8-checker-hybrid-every-name-no-model`) | 2,379 of 2,387 |

No question the route answered before was lost, and none of those answers
changed. Of the 65 Hybrid gained, 43 were asked as "trade payables" of a filer
that prints "accounts payable", 16 as "revenue", "revenues" or "total revenue"
of Amazon and Cisco, and six as ServiceNow's operating or net loss in years it
reported income. BM25 gained 190, most of them revenue asked in a word the
statement does not print: the dense half of Hybrid often gets from "revenue"
to "net sales" on the first search, and a keyword search cannot.

The last row adds "diluted net income per share" and "basic net income per
share", which is what four of the filers call earnings per share: 150 more
questions, all answered from the store, with every earlier answer unchanged.
The checker supports all 2,379.

Leaving the common words out of the keyword search changes the search the
route cites from, and not what the route answers. Run again after that change,
both sets come out as they were under both retrievers: the same 756 and 752
of the 825, the same 2,229 and 2,225 under every name, and each answer the
same sentence as before.

The facts route answers eleven line items. A filing reports many more, and a
question about one of those is answered by a model from the passages. `python
notebooks/answers/line_item_figures.py` asks the plain question for sixteen of
them, such as "What was Cisco's accounts receivable in fiscal year 2024?", of
every FY2024 filing whose store holds one figure for the line, 177 questions,
and grades the answers against the store as the headline questions are graded.
With Hybrid and `ministral-8b-2512`, one run on each side of the change to how
a question is read (see [From a question to an answer](#from-a-question-to-an-answer)):

| 177 line-item questions, FY2024, one run | Read as asking for a figure | Tables among the 16 passages, mean | Right | Right, to fewer digits | A wrong figure or none | Abstained |
|---|---|---|---|---|---|---|
| Before (`line-items-6-common-words-hybrid`) | 0 | 4.5 | 120 | 5 | 48 | 4 |
| Read as figure questions (`line-items-7-figure-questions-hybrid`) | 162 | 11.7 | 145 | 2 | 24 | 6 |
| Final state (`line-items-9-final-hybrid`) | 162 | 11.7 | 148 | 2 | 21 | 6 |

147 of the 177 are right where 125 were, and the wrong answers halve. 27
questions became right and five stopped being. Two of the five are abstentions
where the model had the figure before (Salesforce's purchases of property and
equipment, Micron's capital expenditures), two are a neighbouring figure
(Meta's depreciation of property and equipment for its depreciation and
amortization, and Texas Instruments' tax rate for its tax expense), and one is
Cisco's accounts receivable given as $6.7 billion with a second figure beside
it. The model does not repeat itself, so a question or two of the difference
in any one line is its own, as in the 48.

Twelve of the sixteen names are the new cues. Gross profit, interest expense,
depreciation and amortization and marketable securities are read as figure
questions through the store's labels, which the app's path now reads with.
The fifteen "share repurchases" questions are the ones still read as prose,
on purpose: a filing reports the cash paid for repurchases and the amount
bought under its programme as two figures, the question does not say which,
and read as a figure question it was answered right less often.

None of the 48 test questions and none of the 2,325 headline questions is read
differently, so the tables above stand as they are.

## Streamlit app and components

The Results page reads saved evaluation summaries and per-question files from
`results/<run-id>/` (`questions.jsonl` or model-ablation `report.json`). It does
not rerun retrieval, evaluation or model generation. Scores are computed from
each benchmark's own saved rows: XBRL source, mechanical difficulty or an
`xbrl-` question ID puts a row in Mechanical XBRL; all other rows belong to the
Team benchmark, whatever `source` they carry, or none. Historical
saved group summaries are used only when per-question rows are unavailable.
If neither is available, a warning explains why whole-run scores cannot be
split and are hidden. Stopped runs or runs with fewer readable question rows
than their summaries claim are labelled incomplete; their scores are partial
and are not comparable to a complete run. Reload saved results discovers new
or updated runs, keeps the selected run when it still exists, and clears only
the Results cache, not the caches used by other pages.
The cache keeps aggregate scores rather than full question rows. Up to four
headline tiles precede the tables for the app's default configuration
(#165), separately on each benchmark tab. These show the actual number of
questions finding a right passage in the top 10 (not mean Recall), mean answer
correctness out of 1 (partial credit, never a count of correct answers), actual
refusals, and median saved generation-call time in seconds. Time excludes
retrieval and judging, facts lookups, and zero-time refusals made before calling
a model.
Timed model refusals and genuine zero-time answers still count. The time
unit appears in the label and delta, not twice in the label and value.
Refusal rate alone does not measure a correct decision.
Missing measures are hidden, while a real zero is displayed. C0 deltas require
exactly the same scored question IDs for that measure; proportions use
percentage points, correctness uses score units and latency uses seconds.
The generation-time tile is distinct from the table's answer-time statistic,
which also includes calls that did not reach a model. Mean and median tiles
show their scored question count visibly. Exact ties and differences that round
to zero are neutral, without a directional arrow. If excluding model-free rows
leaves different timed question IDs for C0 and the default, the generation-time
delta is omitted rather than comparing a smaller intersection; its tooltip
explains why.
A saved correctness summary can supply its mean and scored count, but cannot
supply an ID-matched delta. Ten fractionally filled circles visualise the
passage-found proportion alongside its exact accessible count.

One chart carries one message (#166): how often each configuration put a right passage
in the top 10, the app's default and the C0 baseline coloured and the rest
grey, every bar labelled with its own value. Its title is written from the
run's own numbers -- what the default scored, whether that is up from, down
from or level with the baseline, and, where another configuration beat the
default, which one and by how much, rather than leaving the reader to find it
on the chart. Two scores that would read alike in tenths are given as
percentages instead, and a gap under one point -- the precision the title and
the labels print to -- reads as level rather than as a difference the chart
cannot draw. The rate is counted from each question's saved rank, the same
measure as the breakdown below it (#170), so the two cannot disagree about a
question; a run that saved only its means has no ranks to count and says so in
place of the chart. Each benchmark tab keeps all its metric tables in a
collapsed **Full metrics** section below the visual summary, breakdown and
before-and-after view (#171): the plain-language retrieval summary, all raw
retrieval metrics including nDCG and MRR, the answer-model ablation, and answer
quality with its scored counts. Values, column tooltips and benchmark separation
are unchanged. With no retrieval scores, Full metrics starts open so answer-only
runs show their tables immediately; empty tabs have no section.
Duplicate configuration IDs are warned about above the page. Their table rows
remain visible; the page and generated report share one answer-quality chart
data source, drawing one bar per configuration ID and metric.
The run picker and incomplete-run warnings remain at the top of the page.
`python -m src.evaluation.report` still writes the grouped bar chart for report files.
Each retrieval table gives the number of questions its means cover: those
with a gold passage (Relevance-scored) and those with hard negatives. A matrix
run's saved answers add an Answer quality table and chart to the Team tab:
each judged mean beside the number of outputs it scored, and the claim check
counts. They are recomputed from each configuration's `answers.jsonl`, the way
`full_ablation rescore` does; `answer-summary.json` is used only where those
rows are missing, and an `answers.jsonl` that cannot be read or scored is
named in a warning. After a rescore, the retrieval figures come from
`rescored/summary.json`, since rescore leaves the per-question rows as they
were. A configuration answered for fewer team questions than it retrieved for
is labelled incomplete. A saved score counts only when it is a number from 0
to 1; anything else is a blank cell, left out of its mean and its count.
Recall, nDCG and MRR score the same questions, so a question row with any of
the three set to a non-score leaves all three. An answer row missing one of
its judged scores is unreadable, as it is to rescore, and is named in the
"Unscored answers" warning. The page and `python -m src.evaluation.report` build
every table and chart through `src/evaluation/report.py`, so the page and a
generated report cannot disagree.

Under each benchmark's chart, "By question type and difficulty" splits the
default configuration's (C4's) questions into groups and scores each one, on
whether the right passage was found in the top 10 and, where the run saved
judged answers, on answer correctness. Every group shows its question count
and how many of them were scored. A group with fewer than 10 scored questions
(`MIN_GROUP_QUESTIONS` in `src/evaluation/breakdown.py`) is marked too few to
read and its score is not shown. A line above each table names the strongest
and weakest readable groups, as the table shows them to two places, and names
every group tied for either. A grouping with a single group, such as the XBRL
benchmark's question types, is left out. `default_breakdown` in
`src/evaluation/breakdown.py` picks the configuration, the benchmark's
questions and how each question is scored, and the before and after view
scores questions with the same functions, so the Ask page's track record
(#168) can read the same groups by calling it.

The Compare page runs one question through two configurations from the shared
evaluation registry, using the same selected answer model. Each side shows its
effective filters, cited answer, elapsed time and retrieved passages. Passage
overlap is determined by chunk ID: Shared means both configurations retrieved
the passage, while Only left and Only right mark differences. Full passage
text is available below the tables. C0 is excluded because its fixed-size
baseline cannot be built by the interactive stack.

Both configurations run in order and use the existing stack cache. Timings
include loading and verification and can benefit from warmed indexes or cached
answers, so they are demo timings rather than a controlled speed benchmark.
Changing either configuration, the question, filters or provider hides the
saved pair; it shows again without a new run only once every setting is back
to what it was compared with. If one side fails, the other still shows its
answer, with passage overlap labelled Not compared (#39). Provider failures
retain the same settings-repair advice as Ask, including on later reruns.

The app's Ask page reads the processed filings and indexes on this machine,
searches them, sends retrieved passages to the configured answer model,
verifies the result, and shows citations to those filings. Its Browse page
reads the processed passages directly, without an index or model.

On Ask, the resolved company and year filters appear before the search.
Retrieved evidence appears as soon as it is ready, while answer text streams
into the space above it. The checked answer then replaces the draft. If the
model fails, the draft is removed and the retrieved evidence stays visible.
Repeated questions show cached evidence and answers without repeating the
search. Time to evidence depends on index loading, retrieval and reranking;
the page does not promise a fixed one-second search (#42).

The answer slot names the current stage (searching, then writing). Refused or
empty searches draw no evidence panel; the answer explains why it abstained.
Evidence panels start collapsed and reuse Browse's table and safe-link
rendering. Provider and index errors stay above the evidence.

[Getting started](#getting-started) opens the app on the frozen corpus. To
open it on a corpus you built yourself, build that corpus's indexes first (see
[Building the retrieval indexes](#building-the-retrieval-indexes)), then run
`streamlit run src/app/main.py` from the project root. The app checks each
index against the current processed corpus before searching. The sidebar's
Configuration box picks one of the rows in `src/stack.py` and opens on C4, hybrid retrieval with
the metadata filter, so the first Ask also checks the dense index and loads the
embedding model (25 seconds on the team laptop, 0.4 for the next question); C1
is BM25 alone and loads neither. The app opens on hybrid because, with the
sidebar's filters applied, it gets more of the test questions' figures right
than BM25: 26 of 28 against 23 before the table boost was set, 26 or 27 against
25 or 26 with it, and all 28 against 26 or 27 since the keyword search stopped
scoring the commonest words (see
[How often the answers are right](#how-often-the-answers-are-right)). A row
measured without the metadata filter searches every filing, and the sidebar
says so when one is picked.

The sidebar's Answer model box chooses what writes the answer: the local
Ollama model, Mistral's paid API (`ministral-8b-2512`) or SOCLAAS
(`qwen3.6:35b`). The two hosted ones answer in seconds rather than minutes and
need your own key in `.env`, `MISTRAL_API_KEY` or `SOCLAAS_API_KEY`.
It opens on the provider `.env` names with `LLM_PROVIDER`, and on SOCLAAS when
that is unset (#222). Switching it lasts for the browser session and changes
nothing in `.env`. Before this box the provider was `.env`'s alone to choose,
so a `.env` with a key and no `LLM_PROVIDER=mistral` line answered with the
local model, minutes at a time, with nothing on the page to say so. Until #222
the box itself opened on Ollama when `LLM_PROVIDER` was unset, so a laptop
with a SOCLAAS key and no such line still started on the local model. That
default is the app's alone (`APP_DEFAULT_PROVIDER`): a command or a notebook
with `LLM_PROVIDER` unset still answers with Ollama, and `LLM_MODEL` is still
the model of the provider `LLM_PROVIDER` names, which unset means Ollama. With
no `SOCLAAS_API_KEY` the box says so as soon as the page is drawn, and Ollama
is one click away in it. `LLM_PROVIDER=ollama` makes the app open on the local
model.

On C4 with no Item filter, a figure question the facts store answers needs
no provider, whichever is picked: the chat model is built when an answer first
needs one, not when the configuration is loaded. So C4 with Mistral and no
key still answers "What was Apple's total revenue in FY2024?", and a question
that does need the model fails with what the provider lacks. C1 to C3 send
figure questions to the model instead. The facts store looks a figure up by
the company and year the metadata filter applies, and those rows search
without it, so on them the same question fails when the provider cannot
answer (#156). The box does not wait for that. As soon as a provider that
cannot answer is picked, it says under it what the provider lacks and what to
do about it.

An explicit Item filter is enforced for numeric questions too, so with one a
figure question goes to the model rather than the facts store. When the
question, the filters, the configuration or the answer model change, the app
hides the prior answer until Ask is pressed again. While a model is answering,
its prose is written to the page as it arrives, and the checked answer card
replaces it.

The Ask page (#38) shows, in order:

- the question box and Ask. Pressing Enter in the box reads the question;
  Ask answers it.
- the filters the question resolved to, as soon as it is read and before
  anything is searched: the companies, fiscal years and Items, and the
  question type. They follow the sidebar, so a filter changed by hand shows
  there too, and an empty one reads "every company".
- the outcome, the configuration, what wrote the answer (a model, or the facts
  store) and how long it took.
- the answer card with its inline citations. An abstention is stated in its
  place: "No answer from the filings", the reason, and what to try.
- the retrieval trace, four steps that each open onto their detail: how the
  question was read, what was found (every passage the answer was written
  from, in prompt order, with its rank, score, the retrievers that found it,
  whether it was cited, and a link to the filing), what wrote the answer, and
  what the checks found. It is drawn from the answer already given, so
  opening it searches nothing.

The Browse page (#40) reads `data/processed/` directly and needs neither an
index nor an answer model. Its company, fiscal-year and Item menus are
dependent: each contains only values that exist under the choices before it,
so every selectable combination has passages. It shows 25 passages at a time
and makes every page reachable. Each expander is named for its nearest heading
or table caption, then the end of its chunk ID, so no two panels in one
selection read alike (#127): a table with no caption is named from its own
label line, which carries the statement title, where 61 of Apple's 64 FY2025
Item 8 tables used to fall back to "Financial Statements". The full chunk ID is
shown inside, beside a link to the source filing on EDGAR. Prose is marked with
an article icon and rendered as text; table passages are marked with a table
icon and rendered as a horizontally scrollable grid. Repeated headers created
by SEC column spans are collapsed, so currency signs, amounts and percentages
remain together instead of appearing as separate columns; a span over several
distinct figures keeps one column per figure. The exact stored text, as
retrieval sees it, is in a "Stored text" panel under each table.

### Running the demo

The demo serves one fixed snapshot, so nothing is rebuilt or downloaded when
it starts (#51). It is pinned in `src/demo/snapshot.py`:

| Part | Pinned to |
|---|---|
| Configuration | C4, hybrid retrieval with the metadata filter, the row the app opens on, answering with the facts route, decomposition and refusal on |
| Corpus | the [evaluation data v1 release](https://github.com/niclow236/bt4103-team8-sec-filing-assistant/releases/tag/data/evaluation-v1): 28,289 passages from 75 filings, archive sha256 `a716519e…` |
| BM25 index | corpus fingerprint `94c37f13…`, the index the final study searched |
| Dense index | corpus fingerprint `865f2e8d…`, every vector encoded by `bge-base-en-v1.5` at revision `a5beb1e`, 768 dimensions |
| Facts store | the release's `facts.parquet`, sha256 `fead73bf…` |
| Encoder | `BAAI/bge-base-en-v1.5` at revision `a5beb1e`, the revision every run recorded |
| Answer model | SOCLAAS `qwen3.6:35b`, with Mistral `ministral-8b-2512` as the fallback (#179) |

The index fingerprints are the ones `docs/evaluation/full-matrix-20261021-manifest.json`
recorded, so the demo searches the indexes the reported numbers were measured
on, with the same encoder and answer models. Its answer stage is the app's C4,
which looks figures up in the facts store, splits a question across filings
and refuses what no filing answers, while the study's C4 row ran with all
three off. `check` holds the app to that answer stage as well. An index
is pinned by what it was built from rather than by its files' bytes: Chroma's
files differ between two builds of the same corpus, and the fingerprint does
not. A fingerprint covers the passages and not the weights that encoded them,
so the dense index is also held to the encoder its vectors record, the model
and its Hugging Face revision. Running the pipeline does not reproduce the
corpus exactly (the team laptop's own corpus, built from EDGAR in September,
differs from it in 21 of the 28,289 passages), which is why the snapshot
takes the corpus from the release rather than rebuilding it.

Steps 5 to 7 of [Getting started](#getting-started) run the three demo
commands. On the machine that will present, run `prepare` and `check` before
the day and `start` on the day.

**`python -m src.demo prepare`** downloads the release archive (about 9 MB, kept in `data/downloads/`),
checks it against the release's hash, extracts the corpus and facts store,
builds the BM25 index, caches the encoder at its pinned revision, and brings
the dense index up to date. It does only what is missing, so running it again
is quick. A machine with no dense index encodes all 28,289 passages, which
took 6.6 hours on a laptop CPU before the length sort (see
[Building the retrieval indexes](#building-the-retrieval-indexes)); a stopped run resumes where it
left off. `--archive <path>` uses a copy of the archive you already have.

A dense index is updated in place only when every vector in it records the
pinned encoder. If any vector was encoded another way, by another model, at
another revision or under another token limit, `prepare` copies the old index
into `data/replaced-<time>/` and encodes every passage again, because a
passage's digest covers its text and not the weights, so an update in place
would keep those vectors. Vectors record their revision only since #51, so an
index built before then records none and is re-encoded once in the same way,
which takes hours on a laptop CPU. `prepare` also stops before changing
anything if the code no longer builds what the snapshot pins, such as a
changed `EMBED_REVISION`.

A corpus or facts store already on the machine that is not the frozen one is
never overwritten. `prepare` stops and says so, and `prepare --replace` moves
it into `data/replaced-<time>/`, with copies of both indexes, before putting
the frozen one in its place. The frozen corpus and facts store are extracted
beside their places and checked there before anything is moved, so a
`prepare` stopped part-way leaves the machine as it was. When the dense index
records the pinned encoder, it is then updated in place, so a corpus that
differs by a few passages costs minutes, not hours. To go back, move
`data/replaced-<time>/processed/` back to `data/processed/`, and everything in
`data/replaced-<time>/index/`, the facts store included, back into
`data/index/`.

**`python -m src.demo check`** says whether the machine holds every part of the snapshot, one line each, and
sends nothing over the network. It reads every vector's digest and encoder
revision from the dense index, so it takes a few seconds. It also checks the code still builds what
is pinned (a changed `EMBED_MODEL`, default model or C4 fails it) and that
`.env` has a SOCLAAS key. A missing Mistral key is a warning: the demo starts,
but has no fallback. Only the settings are checked, not whether SOCLAAS
accepts the key, so ask one question before the session.

**`python -m src.demo start`** runs the check and opens the app only if it passes, answering with SOCLAAS
`qwen3.6:35b` whatever `.env` names, with Hugging Face set offline
(`HF_HUB_OFFLINE=1`), so a missing encoder fails at once instead of
downloading, and with Streamlit's file watcher off. Picking Mistral in the
sidebar's Answer model box is the fallback. Arguments after `--` go to
Streamlit, for example `python -m src.demo start -- --server.port 8502`. The
first question still loads the encoder from the local cache (about 25
seconds), so ask a throwaway one before the audience arrives.

Generation is the one part that is online by design: the team decided on
19 Oct 2026 that the demo answers with hosted models (#51, #179).

### Where things go in `src/app/`

Each file has one job, so that a second page does not grow its own copy of
what the first one does:

| File | What belongs in it |
|---|---|
| `main.py` | The entry point. Makes the project importable, sets the page title, lists the pages in `PAGES`, and keeps Streamlit's file watcher from importing transformers' alias modules. No page content. |
| `app_pages/<page>.py` | One page, as a script: what is asked, and the order the page is drawn in. It loads through `state.py` and draws with `components.py`. |
| `state.py` | Everything kept between reruns: `corpus_passages`, `load_stack`, `measured` and `result_runs` (cached for the process), `Remembered` (answers already given), `keep` and `kept` (the answer a page is showing, for the `Request` it answers), `Stopwatch`. Also what a page reads from `.env`: `answer_models`. |
| `components.py` | What a page draws from the data it is handed: `filter_sidebar`, `provider_picker`, `configuration_picker`, `resolved_filters`, `answer_summary`, `answer_track_record`, `answer_card`, `abstention_notice`, `retrieval_trace`, Results' `render_results`, and Browse's `corpus_picker`, `corpus_passage_page`, `corpus_passage` and `passage_labels`. A component builds no stack, asks no model and caches nothing. Widget selections, and the keys that reset them, are the only state one holds. |
| `answers.py` | The saved-answers viewer, a command of its own. Not part of the Streamlit app. |

To add a page, write `app_pages/<name>.py` and add one `st.Page` to `PAGES` in
`main.py`. The menu appears once there is a second page.

Issue #37's reusable UI is in `src/app/components.py`, with the Ask page's
pieces from #38.

- `resolved_filters(query, parsed)` shows what will be searched, in the same
  words as the sidebar's own "Searching:" line.
- `configuration_picker(runs)` is the sidebar's Configuration box, and returns
  the id picked. `runs` is `dict(state.measured())`.
- `provider_picker(state.answer_models())` is the sidebar's Answer model box,
  and returns the provider picked, to pass to
  `state.load_stack(config_id, provider)`. `answer_models` asks each
  provider's settings what it lacks with `check_provider` and builds no
  client to do it.
- `answer_summary(answer, config, seconds)` is the row above an answer.
- `answer_track_record(runs, outcomes, config_id=..., question_type=..., answer=...)`
  is the line under one, saying how that configuration's answers to questions
  read the same way scored in the newest saved run that holds a record of them
  (#168), so a retrieval sweep or short run saved later does not hide it. It draws
  nothing unless there is a figure worth standing behind: a saved run, that
  configuration's own questions in it, and at least `MIN_GROUP_QUESTIONS` of the
  type among them. Nor under an answer the facts store wrote or one searched
  filing by filing, since a saved run measures every configuration with the
  facts route and per-filing search off, under an abstention, or from a run
  stopped part way. The line names the model that run measured, since the one
  picked in the sidebar need not be it.
  The record is the configuration's own, not the default's, because the Compare
  page shows two configurations at once and the default's numbers under the
  other side's answer would be the wrong claim. It reads the team benchmark
  only: the mechanical set is generated from the facts store and is numeric
  throughout, so its record for a numeric question says little about one a
  person typed. The figure is the judge's mean correctness, stated as a mean --
  the judge scores an answer from 0 to 1 and gives partial credit, so "right 20
  of 28 times" is not a number the run holds. The type comes from
  `parse_question`, which is also where the benchmark's own `question_type`
  labels come from, so the live reading and the saved label are one vocabulary.
- `abstention_notice(answer)` states an abstention. `answer_card` calls it for
  an abstained answer, so a page does not have to. `answer_card_html` is for
  an answer with claims and refuses an abstention.
- `retrieval_trace(answer, parsed, config, key="trace-id")` draws the four
  steps. `trace_rows(answer)` is the passage table's rows, one per passage.
- `answer_card(answer, key="answer-id")` displays a completed `Answer`. Inline
  markers open and focus the corresponding citation expander without another
  model call. Each expander holds the exact stored passage, the full source
  line (company, ticker, CIK, form, fiscal year, Part, Item, title, filing
  date) and the filing link, with missing metadata labelled unknown. Source
  numbering follows prompt order. Use a distinct, stable key for every card on
  the page. `show_question=False` leaves the question heading out, for a page
  whose question box is directly above the card.
- `filter_sidebar(question, parsed=None)` returns the effective `Query` to
  pass to `answer_question(query=...)`. It reflects companies and years from
  the shared parser and explicit Item mentions such as `Items 7 and 8`.
  Users can override or clear any selection; empty means unrestricted.
  Manual edits survive reruns. A changed question replaces all three filter
  axes, and **Use question filters** restores the extracted selections. Each
  does it by drawing the three boxes as new widgets, not by refilling them,
  so a click that reaches the app with the boxes as they stood before cannot
  put the old selections back (#221).
  Out-of-scope mentions produce a visible warning. Unrecognised Items remain
  selected rather than silently broadening retrieval.

Call the sidebar once per key on every rerun, outside a form. A controller
with an existing retriever can use the components as follows:

```python
import streamlit as st
from src.app.components import answer_card, filter_sidebar
from src.rag import answer_question, verify_answer

question = st.text_input("Question")
query = filter_sidebar(question)
if st.button("Ask", disabled=not question.strip()):
    answer = answer_question(question.strip(), retriever, query=query)
    st.session_state["last_answer"] = verify_answer(answer)
if "last_answer" in st.session_state:
    answer_card(st.session_state["last_answer"], key="last-answer")
```

An explicit Item filter sends numeric questions through normal retrieval,
because the facts shortcut cannot enforce Item filters. Verification remains
explicit: resolved citations alone are not labelled as factual support.
Missing, invalid, unresolved, incomplete and unverified claims carry visible
warning labels; mismatches have a separate label and colour. Model and filing
text is HTML-escaped, and only HTTP(S) filing links are clickable. The fixed
JavaScript click handler uses Streamlit 1.64's
[`st.html`](https://docs.streamlit.io/develop/api-reference/text/st.html);
untrusted text is never inserted into that script.

Acceptance checks are in `tests/test_app_components.py`: source mapping,
escaping, warning states, real Streamlit widget reruns and the Item-filter
handoff to the RAG engine. The Ask page is checked through the entry point in
`tests/test_app_live.py` and `tests/test_app_state.py`, which run
`src/app/main.py` as Streamlit does, with a stand-in for the built
configuration, so they need no index and no model. Run them with:

```bash
python -m pytest tests/test_app_components.py tests/test_app_live.py tests/test_app_state.py -q
```

## The benchmark

The team's questions are in `benchmark/questions.jsonl`, one JSON object per
line, and `benchmark/schema.md` lists the fields each one needs. It holds 150
(#152, then `nicholas-21`). By type they are 88 `numeric`, 44 `factual`, 10
`temporal`, 4 `comparative` and 4 `unanswerable`, and 27 carry hard negatives.
Its chunk ids are those of the current chunker, so a change that renames chunks
makes the loader refuse the file until they are remapped.

```python
from src.evaluation import load_questions

questions = load_questions()   # benchmark/questions.jsonl, checked against data/processed/
```

A second, mechanical benchmark is generated from the XBRL facts store rather
than written:

```bash
python -m src.retrieval benchmark      # benchmark/generated.jsonl, from data/index/facts.parquet
```

Every current-year fact whose value can be found in a passage of the filing it
came from becomes one question, with those passages as its supporting chunks:
12,579 of them on today's corpus with a full facts store, all `numeric` and all `mechanical`. They are
narrow and repetitive by construction, and that is the point -- they are far
too many to write by hand, so they say whether a retrieval change holds across
the corpus or only on the questions someone chose. It needs no network, only
the facts store and a chunked corpus, and it is regenerated rather than
committed: re-chunking renames every chunk, and the loader rejects a benchmark
whose chunk ids no longer exist.

The loader refuses a file it cannot trust rather than skipping the bad lines:
a missing or unknown field, a duplicate `question_id`, a `question_type` other
than the five the RAG engine assigns (`factual`, `comparative`, `temporal`,
`numeric`, `unanswerable`), or a chunk id that is not in the corpus on disk.
The last one is the check that matters over time. Re-chunking renames every
chunk, so a benchmark written against an older corpus fails loudly on load
instead of scoring every retriever at zero.

A question does not have to be about one company in one year. `ticker` and
`fiscal_year` are `null` for a comparison or a change across years, and an
`unanswerable` question has no supporting chunks at all, only hard negatives:
the passages that look relevant, which the system should see and still
abstain from.

`RunResult` in `src/evaluation/records.py` is what the harness will record per
question and retriever: the chunk ids returned, their scores and the latency.
Pass a result and its benchmark question to `score_question` for the shared
retrieval metrics used across retrievers:

```python
from src.evaluation import score_question

metrics = score_question(question, result, k=10)
```

The returned row contains Recall@k, nDCG@k, reciprocal rank, hard-negative
accuracy, the cutoff, question type, retriever, and latency. Unanswerable
questions leave the supporting-chunk metrics unset and are evaluated through
their hard-negative accuracy instead.

Recall@k is the supporting chunks found in the top `k` divided by all the
supporting chunks, found or not: five of twenty in a top 5 is 0.25. Until #140
the divisor was `min(supporting chunks, k)`, which scored that case 1.0 (#97).
No Recall figure in this README moved with the change. The two divisors differ
only for a question with more supporting chunks than `k`, and the generated
benchmark has none: `generate_xbrl_questions` lists at most three supporting
chunks a question, and no cutoff reported here is under 3. nDCG still cuts its
ideal ranking at `k`, as it is defined, so a question with more supporting
chunks than `k` can reach 1.0 on nDCG and not on Recall.

The answer evaluation harness runs the same `answer_question` path and reports
abstentions divided by all completed questions, both overall and separately
for answerable and unanswerable questions. Each summary includes its total,
abstention count, rate and counts by reason. Empty subsets have a `null` rate,
and errors stop the run instead of inflating the abstention count. The one
exception is a failure that asking again may fix, such as Mistral's rate limit,
a server error, a full Ollama queue or a dropped connection (`ProviderBusy`):
the question is asked again after 10 seconds and then after a minute, or after
as long as the provider asks for, up to five minutes. Only the model is asked
again, with the passages and prompt the first attempt built, so a retry does
not search again. Each row records how many times its question was asked, as
`attempts`. When the provider still cannot
answer, or you press Ctrl-C, the run stops there, but the report and
`--answers` file are still written with every question before it, the report's
`stopped` names the question and the error, and the command exits 1. A mistyped
`LLM_PROVIDER` or a missing `MISTRAL_API_KEY` stops the command before it loads
anything. A high rate on answerable questions indicates lost coverage, not
better answer quality.

```bash
python -m src.evaluation benchmark/questions.jsonl --retriever hybrid --run-id hybrid-baseline --output logs/evaluation.json --answers logs/evaluation-answers.jsonl
python -m src.app.answers logs/evaluation-answers.jsonl --output logs/evaluation-answers.html
```

Add `--min-score <value>` for a calibrated floor, `--top-k` for retrieval depth,
`--provider ollama`, `--provider mistral` or `--provider soclaas` to override
`LLM_PROVIDER`, or `--model` to choose one of that provider's models. A
`--provider` other than `LLM_PROVIDER` uses its own default model rather than
`LLM_MODEL`. The JSON report records these settings, individual answers and
aggregate rates. The command needs a populated benchmark and built indexes.
Programmatic runs use
`src.evaluation.evaluate(questions, retriever, config, run_id="baseline")`,
which returns the report. A run that stops part-way raises instead:
`RunStopped`, a `ProviderUnavailable`, when the provider cannot answer, and
`RunInterrupted`, a `KeyboardInterrupt`, on Ctrl-C. Either carries the report
of the questions before it on `.report`, as the command writes it.

Answer-quality evaluation (#47) adds `quality`, `latency_ms` and `cost` to
each result, together with its gold answer and supporting chunk IDs. To score
semantic faithfulness and correctness, add `--judge`:

```bash
python -m src.evaluation benchmark/questions.jsonl --retriever hybrid --no-facts \
  --judge --run-id answer-quality --output logs/answer-quality.json
```

The judge uses the answering provider/model by default; `--judge-model` selects
another model on that provider. Its client is built once and checked against
the recorded model/provider before any answers are generated. It makes a
separate structured call using the versioned `answer-quality-v1` rubric.
Faithfulness scores factual claims against
their own cited passages; correctness compares the response with the gold
answer, accepting equivalent wording and numeric units. Both scores range from
0 to 1, with reasons recorded per question. These are model judgements, so
inspect the reasons and compare with human review before treating them as gold
labels. Use `--judge` for the per-question semantic scoring required by #47;
without it, faithfulness and correctness are null on every row, including
abstentions. Numeric verification and token overlap are not semantic proof.
The separate `answerability_correct` metric always records whether the answer
abstained exactly where the benchmark says it should (1 if so, 0 otherwise).
Only with `--judge`, abstention correctness is 1 on an unanswerable question
and 0 otherwise; a successfully judged answer to an unanswerable question has
correctness 0. Failed judge rows remain unscored even on unanswerable questions.
Faithfulness is null for abstentions because they assert no claims.
Invalid, truncated or filtered output from a working judge records
`judge_failed` and leaves semantic scores unscored for that question. Other
judge failures, including unmapped client errors, stop with a partial report;
retryable failures follow the normal retry policy. Construction-time
configuration errors fail before answering. The already completed answer and
its resources are retained, including on Ctrl-C during judging. A judge stop
records `stopped.stage: "judge"`: its question is retained in `results` and
needs only judging if a caller resumes it. The CLI counts earlier questions
separately, so that retained answer is not reported as "answered before it".
The CLI prints quality means and scored/total denominators so missing scoring
is visible. Judge identity, rubric and
configuration are recorded; judge latency and API cost appear in
`judge_overhead`, separately from query resources.

Citation precision is the number of correctly cited distinct chunk IDs divided
by all distinct resolved cited chunk IDs; recall divides by the distinct gold
chunk IDs. Repeated citations count once, and retrieved but uncited passages do
not count. Empty denominators produce null, so a question with no gold chunks
has no citation recall. An answerable abstention has recall 0. Unresolved and
invalid markers are recorded separately and do not enter resolved-ID precision.
Thus high precision alone does not certify citation validity or coverage.
Report `quality` contains macro means and explicit scored/total denominators.

Per-query stage timings include all outer retrieval searches (including facts
evidence, decomposition and candidate diagnostics), active model attempts,
separate `retry_wait`, and total answer time including verification and waits.
`generate` excludes retry backoff; `other` holds parsing,
facts lookup, prompt construction and verification overhead. The current stack
has no reranker: `rerank` is 0 and `rerank_enabled` is false; hybrid fusion is
included in retrieval. `Answer.latency_ms` retains its original generation-only
meaning. Judge calls are excluded from query timing. `resources` reports mean
stage latency and API costs with known/unknown query counts, including in
partial reports. Its separate `judge_overhead` section aggregates judge
generation time, retry waits, total time and API cost. Per-row judge overhead
uses `latency_ms` for active attempts, `retry_wait_ms` for waits and `total_ms`
for their sum. Time outside retry attempts is recorded with the retry waits.

Hosted API cost requires the provider's token counts and explicit current USD
rates, supplied as `--input-usd-per-million` and `--output-usd-per-million`.
Supply judge rates separately with `--judge-input-usd-per-million` and
`--judge-output-usd-per-million`, especially when using a different judge model.
No rates are hardcoded. Missing prices/usage, or unknown charges from failed
retry attempts, produce null cost with a reason. Facts, pre-model abstentions
and Ollama have zero hosted API cost; this does not price hardware or electricity.
Known usage on invalid, truncated or filtered judge output is retained and
priced when rates are supplied. Each cost record includes observed token
counts, attempted `model_calls`, normally completed `successful_calls` and
`usage_calls` with token-usage records; a billed but invalid response is not counted as a
successful judgement. A cost aggregate's `known_total` is null when no cost is
known, including an empty run; an observed zero-cost run still reports zero.
Programmatic callers can pass `judge=LLMJudge(config)`, `token_prices=TokenPrices(...)`
and `judge_token_prices=TokenPrices(...)` from `src.evaluation.quality` to `evaluate`.

`--no-facts` sends every question to retrieval and generation instead of looking
a numeric one up in the XBRL facts store first, which is the without half of
that comparison. Each row records the `route` that answered it and the report
counts them, so a run that mixes the two reads as what it is. Use `--no-facts`
for `benchmark/generated.jsonl` in particular: those questions are generated
from the same store the route answers from, so leaving it on measures the store
against itself.

`--config` selects a named configuration, `C1` to `C4` as `src/stack.py`
defines them and `python -m src.evaluation.run` measures them, and sets the
retriever and the metadata filter from it: a row measured without the filter is
answered from a search of the whole corpus, and its figure questions go to the
model, since the facts lookup needs the company and year the filter applies.
`--retriever` and the switches below override what the configuration says, and
the report records the configuration it answered with, including any override,
under `stack`. The app's sidebar offers the same configurations and builds
them through the same function, so the system on screen is the system a number
in `results/` describes. The sidebar notes when no run under `results/` has
measured the selected configuration. `C0`, the fixed-size baseline, is built by
the ablation runner only and cannot be selected.

`--no-refusal` searches and asks a model about every question, instead of
refusing one the parser reads as asking for advice or a prediction, or for a
figure of a company outside the corpus. The report counts the rows it refused
as `refused`.

`--no-decompose` searches each question once instead of once per filing. A
question naming more than one company or more than one year is otherwise split
into one search per filing and the results interleaved, so the `FINAL_K`
passages that reach the generator cover every filing the question asks about
rather than whichever one phrases the topic most like the question. Each row
records the `sub_questions` its evidence came from and the report counts the
rows that were split, so the comparison says how many questions it could apply
to at all.

Every answer is put through `verify_answer` before it is recorded, against the
company and year the question is about, as the app checks an answer before
showing it. That holds under a configuration measured without the metadata
filter too: it searches every filing, and its answer is still checked against
the benchmark's company and year. The report's `checks` counts the answered
rows by the worst of the figures each states. A figure is a `mismatch` where a
check contradicts it, `supported` where a passage or the facts store supports
it, and `unverified` otherwise, and an answer is counted as its worst figure:
`mismatch` first, then `unverified`, then `supported`. So a supported answer
is one whose every figure is supported, and one supported claim does not hide
another that could not be checked. `unchecked` is an answer to a question that
asks for no figure and states none; a question that asks for one and is
answered without it is `unverified`. A run then says how many of its answers
a user would see flagged, and
how many hold a figure nothing confirmed. The facts store is read once for the
run.

### Complete C0–C6 experiment

The current [complete matrix](docs/full-ablation.md) (`full-matrix-20261021`, #176)
measures all seven configurations on **150 team + 12,579 frozen XBRL questions
(12,729 per row)**, plus **150 newly evaluated team answers per row**.
C4/C5 retrieval was measured afresh because the archived reference's ranking
sources failed the import compatibility check. No archived answers were reused.

| Row | Team nDCG@16 (146) | XBRL nDCG@16 (12,579) | Team judged correctness (n/150) |
| --- | ---: | ---: | --- |
| C0 | 0.0999 | 0.0117 | 0.3145 (150/150) |
| C1 | 0.1475 | 0.0304 | 0.4109 (150/150) |
| C2 | 0.2610 | 0.2315 | 0.6060 (150/150) |
| C3 | 0.2586 | 0.1711 | 0.6179 (150/150) |
| C4 | 0.5975 | 0.4719 | 0.8710 (150/150) |
| C5 | 0.5163 | 0.4165 | 0.8419 (150/150) |
| C6 | 0.5973 | 0.4719 | 0.8607 (150/150) |

Generation is **SOCLAAS `qwen3.6:35b`**, temperature zero; the independently
configured judge is **Mistral `ministral-8b-2512`**, rubric `answer-quality-v1`.
Correctness includes automatic abstention scoring and is a model assessment,
not human accuracy. The full report separates judged/automatic/failed outputs,
conditional quality denominators, and generation/judge usage and timing.
C0 has projected fixed-window relevance labels; XBRL relevance is facts-derived.

C5 remains experimental. C6 uses C4 evidence with filing decomposition and
post-answer claim verification, with reranking disabled. The app's adopted
retrieval configuration remains C4; verification annotates claims rather than
rewriting answers. The runner enforces this study's exact declared benchmark
counts/digest with `--require-decision-benchmark`, freezes both model identities,
and refuses incompatible resumes.

See [reproduction commands and limitations](docs/full-ablation.md#reproduce-this-complete-study),
[summary](docs/evaluation/full-matrix-20261021-summary.json) and
[provenance/hashes](docs/evaluation/full-matrix-20261021-manifest.json).
The [archived partial study](docs/full-ablation.md#archived-172-matrix-result-c5-based-c6-150-team--1884-xbrl)
retains its original 150 + 1,884 cohort and Mistral answers. The new corpus/coverage
and generator both differ, so cross-study score differences are not a controlled
retrieval comparison. Earlier complete C5 and paired C4/C6 studies remain separate.

### Tables and charts from a run

One command turns a saved run into the tables and charts the Results page
shows, for the written report and slides:

```bash
python -m src.evaluation.report results/full-matrix-20261017
```

It writes `docs/evaluation/<run-id>/` (or `--out DIR`): `ablation.md` with
each benchmark's retrieval table, the answer-model and answer-quality tables
where the run has them and any partial-results warning, plus the bar charts
`ablation.md` embeds: `<benchmark>-retrieval.svg` per benchmark and
`handwritten-answer-quality.svg` for the team answers. It reads only what is
saved and makes no model calls. After a run is repeated or rescored, run the
same command again: it rewrites every file it owns and removes a chart the
new run no longer has, so nothing is edited by hand. Other files in the folder
are left alone. It refuses an `--out` inside any saved run (a folder holding a
`summary.json`), whose files tools such as `tools/report_c6_rebase.py` hash. The generated report for the
archived matrix is [docs/evaluation/full-matrix-20261017/](docs/evaluation/full-matrix-20261017/ablation.md).

### Embedding and generation ablations

Issue #46 compares three embedding configurations and the answer providers;
#163 adds G3, SOCLAAS with `qwen3.6:35b`.
The registry in `src/evaluation/model_ablation.py` records the encoder, vector
width, query and passage prefixes, token limit and index directory together.
`EmbeddingConfig` carries those settings through stack assembly and dense
retrieval. The default index still uses BGE.

Build the processed corpus, BM25 index and facts store, then generate the
benchmark (`python -m src.retrieval benchmark`) as described above. With that
benchmark on disk, run a small comparison:

```bash
python -m src.evaluation.model_ablation embedding \
  benchmark/generated.jsonl --prepare-indexes --limit 14 --run-id embeddings-20261004
python -m src.evaluation.model_ablation generation \
  benchmark/generated.jsonl --no-facts --limit 14 --run-id providers-20261004
```

`--limit` takes an evenly spaced sample across the full file, including its
ends when at least two questions are selected. It does not guarantee that a
small sample covers every company, year or question type; use a larger sample
or the complete benchmark for reported conclusions. Without `--limit`, all
questions are measured. Fourteen questions is a smoke run, not a final result.

E1 is BGE base, E2 MiniLM and E3 E5 base. Each encoder is measured twice:
filtered hybrid retrieval (E1–E3, the C4 retrieval path) and filtered dense-only
retrieval (E1-dense–E3-dense), which isolates the encoder from BM25 fusion.
Both views use the same question filters and indexes. `--top-k` sets their
retrieval cutoff (10 by default); it applies only to the embedding command.
E5 encodes `query: ` and `passage: ` on the corresponding sides. MiniLM reads
256 tokens, compared with BGE and E5's 512. Each row records the actual limit,
indexed and truncated passage counts, truncation rate and median search latency.
When indexes are prepared in that command, it also records elapsed preparation
time (`build_ms`), including loading and validation; a current index can have
no new passages to encode. A run without preparation leaves that field null.

`--prepare-indexes` is incremental and resumes interrupted builds. E1 reuses
`data/index/chroma`; E2 and E3 use sibling directories `data/index/chroma-E2`
and `data/index/chroma-E3`, with their manifests beside them. Incompatible models
are refused, and prefixes participate in vector digests and manifest checks.
Add `--rebuild-indexes` only when re-encoding is intended, such as after changing
a model or token limit. Index preparation only accepts the default corpus
`data/processed` (including a path that resolves to it). Combining
`--prepare-indexes` with another `--processed-dir` is refused before any files
are read or changed: preparing a smaller corpus would remove passages from the
app's own E1 index. Without preparation, `--processed-dir` reaches benchmark
validation and both matrices' retrievers, which still require the fixed indexes
to match that corpus; it does not select separate indexes for a second corpus.
If E2/E3 indexes were already built at `data/index/chroma/E2` or `E3`, move
their directories and their adjacent `.manifest.json` and `.truncated.json`
files to the new sibling names before running again; moving existing indexes
does not require re-encoding.

G1 is local Ollama with the pinned default `llama3.2:3b`; G2 is hosted Mistral
with the app's pinned `ministral-8b-2512`; G3 is SOCLAAS with
`qwen3.6:35b`, pinned by its ID. They share retrieval indexes and use
C4's passage budget and answer settings, including decomposition and refusal.
The facts shortcut is disabled by default so numeric questions exercise the
providers; `--no-facts` states that explicitly. `--with-facts` includes the
shortcut and records that override. The table reports overall abstention,
provider-routed question count and abstention rate, median answer latency and
how many completed questions needed a retry. Reports retain routes and numeric
verification checks. G1 needs Ollama and its model; G2 needs `MISTRAL_API_KEY`;
G3 needs `SOCLAAS_API_KEY`.


Each run writes `report.json` for each configuration and a `summary.csv` and
`summary.json` under `results/<run-id>/`. C, E and G runners share the table
writer and JSON format (`run_id`, `top_k`, `source_commit`, `source_tag`,
`configurations` with configuration objects). Model-specific columns extend the
common C-row columns. `source_commit` and `source_tag` name the commit the run
started from and the release tag on it, so a number in the report can be
traced to the code that produced it (#50). Both are read when the run starts,
not when it ends. The tag ends in `-dirty` when committed files had
uncommitted edits, and is `null` when the commit carries no tag; the commit
then still names the code the run started from, and matches a tag made later.
Uncommitted edits on an untagged commit leave no mark in these two fields. The
chunk sweep's own `commit` (`git describe --dirty`) ends in `-dirty` for them,
and the full matrix and the C5 reference catch edits to `src/` through
`source_files_sha256` in `config.json`; even so, a run meant for the report
should start from a clean checkout of its tag. Both are `null` when
git cannot be read, as in a copy without its `.git` folder, even one that sits
inside another repository. Tags under `data/`
name evaluation-data releases and are not counted. The full matrix and the C5
reference also freeze both in `config.json`, and write them into their own
`summary.json` from there. Reports
retain retrieved chunk IDs and scores for inspection and rescoring. A missing
index or key fails before any question is measured or run directory is created.
A stopped or interrupted provider run saves completed answers, its stop reason
and both summaries before exiting unsuccessfully. Completed runs print the
table and output path. Use a fresh run ID; existing results are never overwritten.

#### Measured on the full corpus

The embedding matrix was measured on 4 October 2026 at application commit
`a0cb411`; the provider matrix was rerun through the standard CLI on
6 October 2026 at `1cf4458` (including main at `840be50`). Both used an
Apple M1 Mac with 16 GiB RAM, macOS 15.6.1, Python 3.13.7, PyTorch 2.14.0,
sentence-transformers 6.0.1, Chroma 1.5.9 and Ollama 0.33.3. Encoders used MPS;
Ollama used Metal. These are real model runs over downloaded SEC filings, separate from the synthetic
regression tests.

The rebuilt corpus contains **75 10-K filings from 15 companies, FY2021–2025,
and 28,289 passages**. All nine corpus checks passed. The facts store contains
41,710 rows; `src.retrieval check` reported both `dense: current` and
`bm25: current`. Every embedding index contains the full 28,289 passages.
The benchmark has 12,579 numeric questions and SHA-256
`63b23a5d81c7e7d0b46f8127b575566c61e23bfebe19c2dc55083efba1541a93`.

To reproduce these runs, activate the project virtual environment as described
in [Getting started](#getting-started), then run the commands below from the
repository root. SEC identity
was configured in the local `.env`; real encoder weights were downloaded before
setting `HF_HUB_OFFLINE=1`.
That flag prevents Hugging Face network lookups, not provider calls.

```bash
python -u -m src.pipeline rebuild
python -u -m src.retrieval bm25
python -u -m src.retrieval facts
HF_HUB_OFFLINE=1 python -u -m src.retrieval embed
HF_HUB_OFFLINE=1 python -u -m src.retrieval check
python -u -m src.retrieval benchmark
HF_HUB_OFFLINE=1 python -u -m src.evaluation.model_ablation embedding \
  benchmark/generated.jsonl --prepare-indexes --limit 1500 \
  --run-id embeddings-real-20261004
```

Each embedding row measures the same **1,500 questions**, with metadata filters
and a retrieval cutoff of 10. Sampling uses file indices
`i * (12579 - 1) // (1500 - 1)`, including both endpoints. This covers all 15
companies and 74 filings, with 1–37 questions per represented filing; PANW
FY2023 is absent from the sample. It is not a balanced or random sample.

| Row | Encoder | Retrieval | Recall@10 | nDCG@10 | MRR@10 | Median search (ms) | Truncated passages |
|---|---|---|---:|---:|---:|---:|---:|
| E1 | BGE base | Hybrid | 0.5870 | 0.4476 | 0.4656 | 223.2 | 0 (0%) |
| E1-dense | BGE base | Dense | 0.4817 | 0.3528 | 0.3732 | 111.8 | 0 (0%) |
| E2 | MiniLM | Hybrid | 0.5778 | 0.4235 | 0.4366 | 151.4 | 15,489 (54.75%) |
| E2-dense | MiniLM | Dense | 0.4249 | 0.2898 | 0.2986 | 71.1 | 15,489 (54.75%) |
| E3 | E5 base | Hybrid | 0.5996 | 0.4689 | 0.4918 | 156.7 | 0 (0%) |
| E3-dense | E5 base | Dense | 0.5479 | 0.4221 | 0.4489 | 82.4 | 0 (0%) |

E5 leads recall, nDCG and MRR in both retrieval views on this sample. Hybrid
retrieval improves all three encoders over their dense-only rows. MiniLM has
the lowest median search latency, but its native 256-token window truncates
54.75% of indexed passages, including 2,094 table passages. BGE and E5 use
512-token windows with no truncation here. These observations do not isolate
truncation as the cause of MiniLM's lower scores or establish a winner for
other question types. This is a single run; differences below about 0.005
should not drive a model choice. The application default remains BGE.

Search latency includes query encoding and retrieval, excluding index
preparation. The CSV records E1 preparation as 10.9 seconds for validation and
reuse of an already built index, E2 as 214.8 seconds and E3 as 1,708.5 seconds
for new index builds. E1's value is not a cold encoding time and must not be
compared as one. Encoder snapshots were BGE
`a5beb1e3e68b9ab74eb54cfd186867f64f240e1a`, MiniLM
`1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, and E5
`f52bf8ec8c7124536f0efb74aca902b2995e5bcd`.

Full precision embedding summaries and the six per-question reports are kept
locally under `results/embeddings-real-20261004/`. Data, indexes, model weights,
logs and run artifacts remain ignored. The description of
[PR #121](https://github.com/niclow236/bt4103-team8-sec-filing-assistant/pull/121)
pastes the complete embedding and provider `summary.csv` files for review.

Both generation rows used the same corpus and default BGE/hybrid C4 stack,
with a **passage budget of 16, facts disabled, decomposition and refusal enabled**,
`grounded_v4` and temperature 0. Each measures 30 questions at indices
`i * (12579 - 1) // (30 - 1)`: 14 companies and 25 filings, with 1–2 questions
per represented filing. PANW is absent. All 30 questions reached the real
provider in each run with retrieved evidence; none was refused before a model
call. The question IDs and C4 stack settings match between the two reports.
The installed `llama3.2:3b` model is Q4_K_M, digest
`a80c4f17acd55265feec403c7aef86be0c25983ab279d83f3bcd3abbcb5b8b72`.

Both providers were measured in one invocation of the supported CLI, with
Ollama running and `MISTRAL_API_KEY` configured in the local `.env`. The runner
preflights both stacks and writes each report and the shared comparison table
directly; no experiment overrides or separate report-combination step are needed.

```bash
HF_HUB_OFFLINE=1 LLM_BASE_URL=http://127.0.0.1:11434 \
  MISTRAL_BASE_URL=https://api.mistral.ai/v1 \
  python -u -m src.evaluation.model_ablation generation \
  benchmark/generated.jsonl --no-facts --limit 30 \
  --run-id providers-real-20261006
```

| Row | Provider | Model | Questions | Abstention | Provider-routed questions | Provider abstention | Median generation (ms) | Retried questions |
|---|---|---|---:|---:|---:|---:|---:|---:|
| G1 | Ollama | llama3.2:3b | 30 | 3.33% | 30 | 3.33% | 28,833.5 | 0 |
| G2 | Mistral | ministral-8b-2512 | 30 | 6.67% | 30 | 6.67% | 1,782.9 | 0 |

Mistral has the lower median generation latency here: 1.78 seconds versus
Ollama's 28.83 seconds. Neither run needed a retry. Mistral abstained on two
questions and Ollama on one; a one-question difference in a 30-question sample
does not establish a reliable abstention advantage. Latency excludes
retrieval, verification and retry waits. Abstention measures willingness to
answer, not correctness or faithfulness. The numeric verifier classified
Ollama's 29 non-abstained answers as 3 supported, 7 mismatch and 19 unverified;
Mistral's 28 as 6 supported, 8 mismatch and 14 unverified. These checks concern
figures, not whole-answer faithfulness, and do not establish a quality winner.

The native per-question reports and full precision summaries are under the
ignored local `results/providers-real-20261006/` directory. PR #121's
description preserves its complete provider CSV alongside the embedding CSV.

All six E rows and both G rows required by issue #46 are measured and
documented. The embedding run's application commit `a0cb411` passed all
**1,229 tests**; the provider rerun's commit `1cf4458` passed all **1,294 tests**.

#### G rows over a full-matrix run's recorded evidence

The `generation` command answers through the app's C4 stack, with
decomposition and refusal on, and judges nothing. To set a generator beside the
answers the [archived partial C0–C6 study](docs/full-ablation.md#archived-172-matrix-result-c5-based-c6-150-team--1884-xbrl) recorded for
C4, `replay` answers the run's recorded C4 rankings with each named G row. It
keeps the matrix's C4 answer settings (no facts, decomposition or refusal
shortcuts) and judges with the model and rubric that judged the run's own
answers. So the generator is the only change:

```bash
python -m src.evaluation.model_ablation replay results/full-matrix-20261017 \
  --rows G3 --run-id generators-c4-20261018
```

The run must be complete, over this corpus and its frozen benchmark snapshot;
anything else is refused before a model is built, and so is a run whose
recorded queries this code would no longer build, as a changed facts store or
company list makes it. Each named row's config is the recorded one with only
the provider and model changed. Any G row can be replayed, so a baseline can be
repeated to measure run-to-run noise; a replay of the model that wrote the
recorded answers is named apart from them, such as `G2-replay`. The table puts
the recorded answers first, as the G row that wrote them, and each replayed
row after, with judged correctness and faithfulness, abstention on unanswerable
and on answerable questions, citation precision, answers with an invalid or
unresolved citation marker, schema failures, answers cut at
`MAX_OUTPUT_TOKENS`, judge failures, median and 95th-percentile (nearest-rank)
generation latency, and mean input and output tokens. A missing key stops the
command before it writes anything, and a stopped row keeps its answers.

The replay was measured on 18 October 2026 at `165963f`, on an Apple M2 with
8 GiB RAM, over `full-matrix-20261017` (#161): the 150 team questions, the
28,313-passage corpus, and the C4 rankings, settings and judge that run
recorded. G2 is that run's own C4 answers, which scored 0.8182 in the
[archived partial C0–C6 study](docs/full-ablation.md#archived-172-matrix-result-c5-based-c6-150-team--1884-xbrl); G3 answered the same
evidence through SOCLAAS. Both were judged by `ministral-8b-2512` with
`answer-quality-v1`, by the command above.

| | G2 `ministral-8b-2512` (Mistral) | G3 `qwen3.6:35b` (SOCLAAS) |
| --- | ---: | ---: |
| Judged correctness (150 of 150 scored) | 0.8182 | **0.8780** |
| Judged faithfulness | 0.9157 | 0.9393 |
| Unanswerable questions abstained (4) | 4 | 4 |
| Answerable questions abstained (146) | 1 | 1 |
| Citation precision | 0.4385 | 0.5605 |
| Answers with an invalid or unresolved citation | 0 | 0 |
| Schema failures | 0 | 0 |
| Cut off at `MAX_OUTPUT_TOKENS` (1,024) | 0 | 0 |
| Judge failures, retried questions | 0, 0 | 0, 0 |
| Median / p95 generation latency | 1,655 / 5,249 ms | **1,002 / 3,755 ms** |
| Mean input / output tokens | 5,154 / 129 | 5,153 / 126 |

G3 is 0.060 more correct, judged question by question over the same evidence:
better on 36 questions, worse on 16 and the same on 98. A paired bootstrap
(10,000 resamples) puts the difference between +0.023 and +0.097 at 95%, and
an exact sign test on the 52 changed questions gives p = 0.008. The gain is
largest on numeric (0.841 to 0.903, 88 questions) and temporal questions
(0.545 to 0.800, 10), and small on factual ones (0.817 to 0.831, 44). Both
abstained on all four unanswerable questions and on the same number of
answerable ones. G3's longest answer used 887 output tokens, a full list of
Meta's risks that finished on its own, so the 1,024-token ceiling still fits.
Its latency is SOCLAAS's on a Sunday evening, a shared school service, and is
not a guarantee. A repeat of the same replay early on 19 October scored 0.8770
(faithfulness 0.934, the same citation precision, median and p95 latency
1,176 and 3,701 ms, still no schema failures or truncations). Temperature 0 on
a shared server is not exactly repeatable, but the difference from G2 is not
one run's luck.

The answers' latency excludes retrieval, which was recorded rather than run.
This is one run of each generator, judged by a smaller model than G3, so the
judge's own preferences are part of the measurement, as they were for every
row of the complete experiment. The summary and each question's paired scores
are in `docs/evaluation/generators-c4-20261018-summary.json` and
`docs/evaluation/generators-c4-20261018-paired.json`.

**Decision.** The team decided on 19 October 2026 (#179) that the hosted app
and the demo answer with SOCLAAS and `qwen3.6:35b`, in place of
`ministral-8b-2512`. It is significantly more correct on this benchmark,
equally careful about what the filings do not answer, and faster. Mistral's
`ministral-8b-2512` stays one click away in the app's Answer model box as the
fallback, for when SOCLAAS is down or a limit is hit. The switch is
configuration, not code: the host's environment and each member's `.env` set
`LLM_PROVIDER=soclaas` and leave `LLM_MODEL` unset, so the model is pinned by
its ID. `DEFAULT_PROVIDER` stays `ollama`, so a fresh clone with no keys still
answers. Since #222 the app's Answer model box also opens on SOCLAAS when
`LLM_PROVIDER` is unset (`APP_DEFAULT_PROVIDER`), because an app started
without that line opened on the local model. That is the one part of the
switch that is code, and it changes the box alone: commands and notebooks
keep `DEFAULT_PROVIDER`.

SOCLAAS is a school service for teaching and experiments. Its usage page, read
on 19 October 2026, gave default limits of 90 requests a minute and $80 a day
per user, and the 352 SOCLAAS requests this work made cost SoC $0.79, as its
usage record showed: about $0.0022 each, so a full replay is about $0.34. A
question on the Ask page sends SOCLAAS at most one request, and one on the
Compare page two, one per side. A question the app refuses, one the facts store
answers and one whose search finds nothing send none, and the app does not
ask again after a failure. So one SoC account's limit supports about 90
questions or 45 comparisons a minute. On the host that is shared by everyone
using the hosted app, and by anyone else answering with a key from the same
SoC account, so a host key made from a presenter's account shares that
presenter's limits. Every presenter makes their own key.

### Chunk-size sweep

`CHUNK_CHAR_BUDGET` is 1,800 characters because that much prose fits the 512
tokens bge reads. That was reasoned from the encoder's limit and had not been
measured. Issue #45 asks for the measurement: the corpus cut at 1,200, 1,800,
2,400 and 4,000 characters, and retrieval reported at each size as a curve.

```bash
python -m src.evaluation.chunk_sweep --run-id chunk-sweep-20261007
python -m src.evaluation.chunk_sweep --run-id bm25-sizes --retrievers bm25
python -m src.evaluation.chunk_sweep --run-id fy2025 --fiscal-years 2025 --per-filing 100
```

The one command cuts `data/interim/` again at each size, generates the
benchmark for each cut, builds a BM25 and a dense index over each, asks every
size the same questions and writes `results/<run-id>/`. It needs
`data/interim/` and the facts store. Each size is a build of its own under
`data/sweep/<budget>/`, with its passages, `bm25.pkl`, `chroma/` and manifest.
Nothing is written to `data/processed/` or `data/index/`, so a sweep cannot
leave the app searching a corpus its indexes were not built for. The app's
dense index is opened to read the vectors it already holds, and `--no-reuse`
leaves it unopened.

Three things keep the sizes comparable:

- The overlap and the table budget follow the prose budget, through
  `constants.overlap_for` and `constants.table_budget_for`: 200, 300, 400 and
  667 characters carried over, and 480, 720, 960 and 1,600 a table passage.
  A sweep that moved the prose budget alone would report a curve the tables
  never moved along. `python -m src.pipeline chunk --budget 2400` by itself
  keeps the 300-character overlap, so it does not cut what the sweep's 2,400
  build holds.
- Every size is asked the same questions. Re-chunking renames every passage,
  so a benchmark written for one cut cannot score another. The mechanical XBRL
  benchmark is generated again for each build from the same facts store, only
  the questions every build can be asked are kept, and the same number is
  drawn from each filing with a fixed seed. A filing is one accession, so a
  10-K and an amendment to it for the same year would each be drawn from.
- Every size is scored at two cutoffs, because a larger passage is more text.
  Over the whole corpus BM25's top 10 holds 7,388 characters on average at
  1,200 and 26,863 at 4,000, which is 3.6 times the text. So each size is also
  scored on as many passages as are sure to fit the prompt the app sends
  today, `FINAL_K` passages of `CHUNK_CHAR_BUDGET` characters: the top 24, 16,
  12 and 7. The number is rounded down, so a size given with `--budgets` that
  does not divide that prompt is never allowed more text than it holds.

Because the questions are the same, a row also records how many of them it
finds that the 1,800-character row misses, and how many 1,800 finds that it
misses. A gap between two rates is made of those two counts, and where they
are close the run does not tell the sizes apart.

The dense index is what a sweep costs. On the laptop the runs below were made
on, bge encodes about 2.3 passages a second at 1,200 characters and about one
a second at 2,400 and 4,000, and over the whole corpus the three sizes the app
has not indexed hold 79,639 passages: half a day. Four things keep that in
hand:

- A build first copies the vectors another index already holds for the same
  text, matched on the digest each vector stores. The 1,800 build is the
  corpus the app indexed, so it encodes only the passages the app's index
  does not hold as they now read. When the FY2025 filings were first encoded,
  on 7 October, the 2,400 and 4,000 builds copied 731 of 4,170 and 822 of
  2,783 passages, the ones that read the same at every size. A build that
  already holds vectors encodes only the passages that have changed since:
  the 8 October run below encoded 766 across its four builds. Nothing is copied into a build whose vectors were
  encoded another way, by another model or reading fewer tokens of a passage:
  the run stops before it changes that index and says to delete
  `data/sweep/<budget>/chroma`, after which the same command encodes it afresh.
- `--retrievers bm25` encodes nothing, and takes 17 minutes over the whole
  corpus.
- `--tickers` and `--fiscal-years` narrow the corpus, and the questions with
  it.
- Every size is cut and given its questions before an index is built, so a run
  with no filing in scope or nothing to ask is refused in minutes. Every
  build is then finished before a question is asked or the run directory is
  made. A run that stops while it is encoding has used no run id, and running
  the same command again carries on from the vectors it had stored. A run
  that stops once it has written a row has used its run id: run it under a
  new one, and it finds every build already made.

#### Measured

Two runs, both on 8 October 2026 at commit `8888a9c`, on a Windows 11 laptop
with an Intel i5-1135G7 (4 cores), 16 GB of memory and no GPU: Python 3.10.11,
PyTorch 2.14.0 on the CPU, sentence-transformers 6.0.1 and Chroma 1.5.9. They
read the downloaded filings, not the synthetic ones the tests cut. The figures
and fingerprints below are those of `8888a9c`, whose chunker is `main`'s: no
commit since has changed `src/pipeline/`. Recall@10 has been divided by every
supporting passage since #140, not by at most 10, and scoring every row of both
runs that way gives the same figures, since no question names more than three.

They replace two runs of 7 October at `e90b2d0`, made before #136 changed
which flattened blocks the chunker keeps. #136 keeps a block while any digit
of a figure in it is uncovered: 24 more passages at 1,800 characters (28,313
against 28,289), and 28, 13 and 5 more at the other sizes. The benchmark
generates 12 more questions from them, so the fixed seed draws a slightly
different 1,490, of which 1,441 are the ones the earlier run asked. No hit
rate in the tables below moved by more than 0.6 of a point. The one change of
order is hybrid's in the app's prompt, where 1,800 and 2,400 swapped (80.2%
and 80.3% before, 80.2% and 80.0% now), two sizes the paired counts call level
in both runs.

```bash
python -m src.evaluation.chunk_sweep --run-id chunk-sweep-bm25-20261008 --retrievers bm25
python -m src.evaluation.chunk_sweep --run-id chunk-sweep-fy2025-20261008 \
  --fiscal-years 2025 --per-filing 100
```

The first is BM25 over all 75 filings. The second is BM25, dense and hybrid
over the 15 filings that report on fiscal 2025, because encoding the three
sizes the app has not indexed is half a day on this CPU over the whole corpus
and was about two and a half hours over those filings when they were first
encoded.

`summary.csv` and `summary.json` of both runs are committed under `results/`,
as #45 asks, and each row in them carries the fingerprint of the build it was
measured on. They are the one exception to the rule that a run's output is not
committed (see `.gitignore`): 47 KB between the four files, and a retrieval
row comes out the same when the same commit measures the same corpus again.
The per-question files stay local.

**BM25, the whole corpus.** 1,490 questions: 20 drawn from each of the 75
filings, and the 17 and 13 that Palo Alto Networks' FY2024 and FY2025 filings
have. A question names 1.9 supporting passages on average at every size.

|  | 1,200 | 1,800 | 2,400 | 4,000 |
|---|---:|---:|---:|---:|
| Passages in the build | 44,716 | 28,313 | 20,996 | 13,927 |
| Median passage, characters | 698 | 1,180 | 1,666 | 2,467 |
| Recall@10 | 0.507 | 0.555 | 0.565 | 0.586 |
| nDCG@10 | 0.368 | 0.410 | 0.424 | 0.440 |
| MRR@10 | 0.372 | 0.419 | 0.431 | 0.449 |
| Supporting passage in the top 10 | 63.3% | 68.5% | 69.5% | 71.8% |
| Found only at this size / only at 1,800 | 25 / 103 |  | 64 / 49 | 90 / 41 |
| Characters in the top 10, mean | 7,388 | 11,356 | 15,499 | 26,863 |
| Passages that fill the app's prompt | 24 | 16 | 12 | 7 |
| Supporting passage in the app's prompt | 73.1% | 73.8% | 71.6% | 66.6% |
| Found only at this size / only at 1,800 | 48 / 59 |  | 33 / 66 | 32 / 139 |
| Characters in that prompt, mean | 18,201 | 18,521 | 18,735 | 18,470 |
| Median search, ms | 159 | 97 | 72 | 54 |

Passage for passage, a larger passage ranks better. The top 10 holds a
supporting passage for 63.3% of the questions at 1,200 characters and 71.8% at
4,000, and Recall, nDCG and MRR rise at every step. The step from 1,200 to
1,800 is 103 questions found only at 1,800 against 25 found only at 1,200.
The step from 1,800 to 2,400 is 64 against 49, which an exact sign test on
those 113 questions puts at p = 0.19, so this run does not tell those two
apart. 4,000 is ahead of 1,800 by 90 against 41.

That top 10 is not the same amount of text: 7,388 characters at 1,200 and
26,863 at 4,000. Given the room in the prompt the app sends, which BM25's
passages filled to about 18,500 characters at every size, the order turns
over. 1,200 and 1,800 are level (48 against 59, p = 0.33), 2,400 is behind
1,800 (33 against 66, p = 0.001), and 4,000 is well behind (32 against 139):
seven passages of 4,000 characters hold the answer for 66.6% of the questions,
where sixteen of 1,800 hold it for 73.8%. The sign test treats the questions
as independent, which twenty drawn from one filing are not quite, so read a p
near 0.05 as undecided.

The fall at the larger sizes is in the questions a table answers. Grouped by
what supports a question at 1,800 characters, the share with a supporting
passage in the app's prompt:

| Supported by | Questions | 1,200 | 1,800 | 2,400 | 4,000 |
|---|---:|---:|---:|---:|---:|
| Tables only | 1,063 | 76.3% | 77.0% | 74.8% | 68.6% |
| Tables and prose | 307 | 72.6% | 73.6% | 70.4% | 67.8% |
| Prose only | 120 | 45.8% | 45.8% | 46.7% | 46.7% |

A figure only prose states is found for under half the questions at every
size, and no size moves it.

**BM25, dense and hybrid, the 15 FY2025 filings.** 1,413 questions: 100 drawn
from each filing, and the 13 that Palo Alto Networks' has.

|  | 1,200 | 1,800 | 2,400 | 4,000 |
|---|---:|---:|---:|---:|
| Passages in the build | 8,931 | 5,639 | 4,173 | 2,785 |
| Cut short by the encoder at 512 tokens | 0 | 0 | 109 (2.6%) | 1,471 (52.8%) |
| **BM25** |  |  |  |  |
| Recall@10 | 0.498 | 0.550 | 0.567 | 0.581 |
| nDCG@10 | 0.363 | 0.406 | 0.417 | 0.430 |
| MRR@10 | 0.368 | 0.413 | 0.422 | 0.434 |
| Supporting passage in the top 10 | 63.1% | 68.5% | 71.0% | 71.8% |
| Found only at this size / only at 1,800 | 27 / 104 |  | 69 / 34 | 93 / 46 |
| Characters in the top 10, mean | 7,400 | 11,312 | 15,555 | 26,540 |
| Supporting passage in the app's prompt | 74.3% | 74.2% | 73.0% | 66.3% |
| Found only at this size / only at 1,800 | 54 / 53 |  | 44 / 61 | 47 / 159 |
| Characters in that prompt, mean | 18,357 | 18,476 | 18,888 | 18,292 |
| **Dense** |  |  |  |  |
| Recall@10 | 0.464 | 0.508 | 0.519 | 0.514 |
| nDCG@10 | 0.325 | 0.366 | 0.373 | 0.371 |
| MRR@10 | 0.335 | 0.379 | 0.386 | 0.384 |
| Supporting passage in the top 10 | 61.1% | 66.0% | 66.7% | 66.5% |
| Found only at this size / only at 1,800 | 65 / 135 |  | 77 / 68 | 88 / 81 |
| Characters in the top 10, mean | 4,086 | 5,307 | 6,213 | 7,307 |
| Supporting passage in the app's prompt | 72.5% | 72.1% | 69.1% | 60.7% |
| Found only at this size / only at 1,800 | 77 / 71 |  | 42 / 84 | 28 / 190 |
| Characters in that prompt, mean | 9,887 | 8,550 | 7,467 | 5,055 |
| **Hybrid** |  |  |  |  |
| Recall@10 | 0.554 | 0.610 | 0.633 | 0.654 |
| nDCG@10 | 0.420 | 0.469 | 0.489 | 0.507 |
| MRR@10 | 0.439 | 0.488 | 0.507 | 0.523 |
| Supporting passage in the top 10 | 69.9% | 75.9% | 77.9% | 80.0% |
| Found only at this size / only at 1,800 | 30 / 116 |  | 63 / 35 | 94 / 37 |
| Characters in the top 10, mean | 4,754 | 6,560 | 8,195 | 11,154 |
| Supporting passage in the app's prompt | 79.3% | 80.2% | 80.0% | 75.4% |
| Found only at this size / only at 1,800 | 48 / 60 |  | 44 / 47 | 46 / 114 |
| Characters in that prompt, mean | 13,633 | 11,752 | 10,228 | 7,183 |

BM25 does on these filings what it did on the whole corpus.

Dense search gains from 1,200 to 1,800: in the top 10, 135 questions are
found only at 1,800 against 65 only at 1,200. It gains nothing after that.
2,400 and 4,000 are level with 1,800 in the top 10 (77 against 68, and
88 against 81) and behind it in the prompt. At 4,000 characters the encoder
reads only the first 512 tokens of 1,471 of the 2,785 passages. At 2,400 it is
109 passages, and at 1,800 and under none.

Hybrid, which is what the app searches with, follows BM25 in the top 10:
each larger size finds more. In the app's prompt 1,200, 1,800 and 2,400 are
level (79.3%, 80.2% and 80.0%; 48 against 60, and 44 against 47), and 4,000
is behind (46 against 114).

The prompt cutoff is a number of passages: as many of a size as are sure to
fit. BM25's passages fill it to about 18,500 characters at every size. Dense
and hybrid return table passages, which are shorter than the budget, so the
same cutoff held 13,633 characters at 1,200 and 7,183 at 4,000 for hybrid,
and 9,887 and 5,055 for dense. There the larger sizes are compared on less
text. `python notebooks/retrieval/chunk_sweep_equal_text.py chunk-sweep-fy2025-20261008`
scores the same rankings again at an equal amount of text, from the run's
per-question files. Each row of those files holds the passages that support
its question and the length of every passage it ranked, so a run is scored
against what it was measured against whatever a later run has since written
under `data/sweep/`. Both runs here store them. For a run written before a row
held either, such as the two of 7 October, the script reads both from the
builds under `data/sweep/`, and first checks the builds are the ones the run
measured: each corpus by its fingerprint, and each benchmark by working out
again, for every row, whether its question was found at both cutoffs and its
Recall. A run that fails either check is refused. The table below is what the
script prints for the second run. The share of questions with a supporting
passage in the first 4,000 characters of a ranking:

|  | 1,200 | 1,800 | 2,400 | 4,000 |
|---|---:|---:|---:|---:|
| BM25 | 53.7% | 51.2% | 47.0% | 37.3% |
| Dense | 59.9% | 60.8% | 59.1% | 55.8% |
| Hybrid | 67.5% | 70.1% | 69.2% | 66.2% |

On equal text BM25 does better the smaller the passage, dense is within two
points from 1,200 to 2,400, and hybrid is highest at 1,800 and 2,400. 4,000 is
the lowest of the four for all three. A run stores a ranking to its deeper
cutoff only, and for 3% of the dense rankings at 4,000 those ten passages
held less than 4,000 characters. For every other row it is under 1%.

So which size is ahead depends on what is held fixed. Given the same number
of passages a larger passage wins, because it is more text. Given the same
room in the prompt, or the same amount of text, the largest size loses and
the other three are close, with 1,800 at or beside the top for the hybrid
search the app uses. The app runs with a prompt of fixed size, and under that
nothing in these runs argues for moving `CHUNK_CHAR_BUDGET` from 1,800 while
bge is the encoder. The dense rows say why not to raise it far: past 1,800
the encoder no longer reads every passage to its end.

What the runs do not say:

- The dense and hybrid rows cover 15 of the 75 filings. The whole-corpus run
  is `python -m src.evaluation.chunk_sweep --run-id <a new id>` with no other
  flag. It carries on from the vectors these runs stored, and the rest is
  about half a day of encoding on this laptop.
- Every question is a figure looked up in a filing. Nothing here measures a
  question that needs an argument read across paragraphs, which is where a
  larger passage would be expected to help. The sweep ran before
  `benchmark/questions.jsonl` was committed, and its factual and temporal
  questions have not been put through it.
- These are retrieval rates. The app answers most figure questions from the
  facts store before it searches, so they are not how often the app gets such
  a question right.
- One draw of questions, with seed 4103, and one run of each. The paired
  counts say how far a gap between two sizes can be read.
- The search times are a laptop's, with each size searched to its own deeper
  cutoff, and show a direction more than a figure.

The fingerprint of each build, as its indexes wrote it. A row's own columns
in the committed files hold the full values:

| Run | Size | Corpus fingerprint | Dense fingerprint |
|---|---|---|---|
| `chunk-sweep-bm25-20261008` | 1,200 | `412f79877d4b23bd` | not encoded |
|  | 1,800 | `4b65586acdb987c1` | not encoded |
|  | 2,400 | `6acf02d196b39853` | not encoded |
|  | 4,000 | `4c863d17adb9f8aa` | not encoded |
| `chunk-sweep-fy2025-20261008` | 1,200 | `ecb467950b75f9f2` | `c340274524b5d4ce` |
|  | 1,800 | `17d2d2bdcf4c5be4` | `b68e83bbb8a605f5` |
|  | 2,400 | `ce8687164293cb5b` | `08c33deb2a923831` |
|  | 4,000 | `24e433bbbb9a92af` | `399dfe28896c25fe` |

## Team and course

BT4103 Business Analytics Capstone, Team 8, AY26/27 Semester 1, supervised by A/Prof Oh Hyelim. The main milestones are the requirements presentation in Week 6, the interim presentation in Week 9, and the final presentation in Week 13, with deliverables handed over the following week.

## Contributing

Read `GIT_WORKFLOW.md` before pushing. Work on a branch, open a pull request, and get one review before merging into `main`. Do not commit large filing data or secrets.

## Note

This is an academic project that uses only publicly available data. Nothing here is financial advice.
