#!/usr/bin/env bash
cd "$(dirname "$0")"; until [ -f labels/judge_gpt-oss-20b.parquet ] && [ -f labels/judge_qwen3-8b.parquet ]; do sleep 20; done; sleep 5
../mi_venv/bin/python -W ignore label.py merge > logs/merge.log 2>&1
