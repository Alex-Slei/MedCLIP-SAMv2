#!/bin/bash
# Run experiments/run_prompt.sh for every prompt in experiments/prompt_list.csv.

set -o pipefail 

SPLIT=$1
CSV=experiments/prompt_library.csv
LOG=outputs/run_all_${SPLIT}.log

if [ "$SPLIT" != "test" ] && [ "$SPLIT" != "val" ]; then
    echo "Usage: bash experiments/run_all.sh <val|test>"
    exit 1
fi

# Get the list of prompt IDs from the CSV
IDS=$(python -c "
import csv
for r in csv.DictReader(open('$CSV', newline='', encoding='utf-8')):
    print(r['prompt_id'].strip())
")

COUNT=$(echo "$IDS" | wc -l)
mkdir -p outputs
echo "Running $COUNT prompts on $SPLIT. Log: $LOG" | tee -a "$LOG"

N=0
FAILED=""
for ID in $IDS; do
    N=$((N + 1))
    echo "===== [$N/$COUNT] $ID ($SPLIT) $(date '+%H:%M:%S') =====" | tee -a "$LOG"
    if ! bash experiments/run_prompt.sh experiments/prompts/${ID}.json ${ID} ${SPLIT} 2>&1 | tee -a "$LOG"; then
        echo "FAILED: $ID ($SPLIT)" | tee -a "$LOG"
        FAILED="$FAILED $ID"
    fi
done

echo "Finished $COUNT prompts on $SPLIT at $(date '+%H:%M:%S')" | tee -a "$LOG"
if [ -n "$FAILED" ]; then
    echo "Failed this run:$FAILED (rerun the same command to retry them)" | tee -a "$LOG"
else
    echo "No failures." | tee -a "$LOG"
fi