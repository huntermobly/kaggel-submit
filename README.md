# Smart router agent

Answers greetings and thanks directly. It upserts supplied notes into an in-memory Qdrant collection for each request. Knowledge questions use sparse text search first. If there are no hits, Qdrant uses character similarity to find alternate spellings and excludes weak matches. The local demo uses extractive answers without a model key. [Qdrant vectors](https://qdrant.tech/documentation/manage-data/vectors/)

## Run locally

Use Python 3.11 or newer with pip and venv available.

If Ubuntu with Python 3.14 reports that `ensurepip` is unavailable, install the venv package in your Ubuntu terminal. It provides pip when you create the virtual environment. [Ubuntu package](https://packages.ubuntu.com/resolute/python3.14-venv)

```bash
sudo apt update && sudo apt install python3.14-venv
```

```bash
cd ~/agents &&
python3 -m venv .venv &&
source .venv/bin/activate &&
python -m pip install -r requirements.txt &&
python -m unittest discover -s tests -v &&
python -m agent &&
python -m agent 'Hello!'
```

For custom notes, save one `id: text` record per line and run `python -m agent --notes notes.txt 'Your question'`.

The local submission tests exercise the entry point from `agent_config.yaml` through the installed HiDevs runner. They use real in-memory Qdrant and an offline response for the Google SDK test.

```bash
python -m unittest discover -s tests -p test_submission.py -v
```

## Run the HiDevs evaluation

Use the same virtual environment from the project root. The dependencies accept HiDevs CLI 0.1.9 and newer 0.1.x releases. If you already validated your HiDevs login, the CLI reuses it. [HiDevs evaluator package](https://pypi.org/project/hidevs-eval/)

Gemini receives the question and up to four eligible notes returned by Qdrant. It selects an answer from those notes or declines to answer. The agent verifies each quote against the retrieved text. [Gemini API](https://ai.google.dev/gemini-api/docs)

The agent and HiDevs both read `requirements.llm.model` in `agent_config.yaml`. The configured Gemini model uses its full resource name, `models/gemini-3.5-flash-lite`. If Gemini rejects a request or is unreachable, the agent logs the error and tries to extract an answer from the retrieved notes.

```bash
cd ~/agents
bash run-eval.sh
```

For local use, put an unquoted Gemini API key on the `GEMINI_API_KEY=` line in `~/agents/.env`. Keep that file out of submission archives. The script checks the exported key variable first, then reads `.env`, then prompts if needed. It runs a live demo and starts all three HiDevs levels if the demo succeeds.

The submission entry point also reads the project's `.env` when `GEMINI_API_KEY` is unset. This works with the direct `hidevs-eval eval --config agent_config.yaml` command. For an offline demo, use `GEMINI_API_KEY= python -m agent`.

To keep the Level 1 trace available for troubleshooting, run `bash run-eval.sh --level 1`. Gemini failures show a status or error category with the response body omitted.

The config maps the agent response to `report.text`, `agent.route`, and `run.status`. Greetings with supplied notes record `qdrant.upsert`. Knowledge questions record both `qdrant.upsert` and `qdrant.search`. Tool errors return an empty answer and map to `failed`.

The response includes `source_ids` as provenance metadata. It contains the ID of the passage supporting a search answer and is empty for direct replies, unanswered questions, and failures. The sprint's mapped `report.text` stays a plain answer.
