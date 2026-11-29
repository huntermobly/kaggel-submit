#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

if [[ ! -x .venv/bin/python || ! -x .venv/bin/hidevs-eval ]]; then
    printf '%s\n' 'Install the dependencies in ~/agents/.venv before running the benchmark.' >&2
    exit 1
fi

if [[ -z ${GEMINI_API_KEY:-} && -f .env ]]; then
    while IFS= read -r line || [[ -n $line ]]; do
        if [[ $line == GEMINI_API_KEY=* ]]; then
            GEMINI_API_KEY=${line#GEMINI_API_KEY=}
            GEMINI_API_KEY=${GEMINI_API_KEY%$'\r'}
        fi
    done < .env
fi
if [[ -z ${GEMINI_API_KEY:-} ]]; then
    if ! IFS= read -rsp 'Paste your Gemini API key, then press Enter: ' GEMINI_API_KEY; then
        printf '\n%s\n' 'Could not read the Gemini API key.' >&2
        exit 1
    fi
    printf '\n'
fi
if [[ ! $GEMINI_API_KEY =~ [^[:space:]] ]]; then
    printf '%s\n' 'The Gemini API key is empty.' >&2
    exit 1
fi
export GEMINI_API_KEY

if ! .venv/bin/python -m agent; then
    printf '%s\n' 'The live demo failed. Check Gemini access before scoring the agent.' >&2
    exit 1
fi

exec .venv/bin/hidevs-eval eval --config agent_config.yaml "$@"
