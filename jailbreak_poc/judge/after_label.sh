#!/usr/bin/env bash
# GPU 1: once the first BIPIA label judge is done, take the judge's smaller test sets (finished ones are skipped).
cd "$(dirname "$0")/.."; until [ -f bipia/labels/judge_gpt-oss-20b.parquet ]; do sleep 15; done
for try in 1 2 3; do sleep 20; GPU=1 judge/run.sh --splits test_bipia test_hard test_ood_time > judge/logs/judge_gpu1.log 2>&1 && break; done
