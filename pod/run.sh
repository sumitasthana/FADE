#!/usr/bin/env bash
# Pod runner: run one or more configs on a Runpod pod, then release the pod.
#
# Use, in a terminal on the pod, from the repo folder:
#   nohup bash pod/run.sh configs/<name>.json > run.out 2>&1 &
# Several configs run one after the other:
#   nohup bash pod/run.sh configs/<first>.json configs/<second>.json > run.out 2>&1 &
# The entry script comes from the config name: stage0_<...>.json runs
# experiments/stage0.py, stage1_<...>.json runs experiments/stage1.py.
#   tail -f run.out
# After a crash or a stop, give the same command again. Finished seeds are skipped.
#
# What it does, in order:
#   1. Checks that the four bucket settings are there. Stops at once if not.
#   2. Does a smoke run of every config: tiny data, about a minute. Stops at once if one fails.
#   3. Does the full runs, in the order given. Each finished seed is saved in the bucket.
#   4. Uploads the log to the bucket and releases the pod. This step also runs
#      when the full run fails or is killed.
#
# Settings, given as environment variables:
#   ON_FINISH=stop       (default) stop the pod. The GPU is released, the disk is kept.
#   ON_FINISH=terminate  delete the pod and its disk. Results are safe in the bucket.
#   ON_FINISH=keep       leave the pod on. It keeps billing.
#   MAX_HOURS=24         (default) end each config's run after this many hours, so a hung job also ends.

set -u
: "${1:?Give the config file. Example: bash pod/run.sh configs/stage0_m_randlabels_tasks30.json}"
# Paths from the repo folder, so they still work after the cd below.
CONFIGS=("$@")
# The entry script for a config: the part of the file name before the first "_".
script() { echo "experiments/$(basename "$1" | cut -d_ -f1).py"; }
ON_FINISH=${ON_FINISH:-stop}
MAX_HOURS=${MAX_HOURS:-24}

# Work from the repo folder, wherever the script was called from.
cd "$(dirname "$0")/.."
# Everything printed from here on also goes to run.log, which is uploaded at the end.
exec > >(tee run.log) 2>&1

# --- 1. Checks before any training -------------------------------------------
# The bucket settings may arrive under a longer name. Pod secrets get the
# prefix RUNPOD_SECRET_. On Colab we used the prefix FADE_. Copy to the plain name.
missing=0
for name in R2_ENDPOINT R2_ACCESS_KEY_ID R2_SECRET_ACCESS_KEY R2_BUCKET; do
    for prefix in RUNPOD_SECRET_ FADE_ RUNPOD_SECRET_FADE_; do
        long="${prefix}${name}"
        if [ -z "${!name:-}" ] && [ -n "${!long:-}" ]; then
            export "$name=${!long}"
        fi
    done
    if [ -z "${!name:-}" ]; then
        echo "MISSING SETTING: $name. Set it in the pod, or with: export $name=..."
        missing=1
    fi
done
if [ "$missing" = 1 ]; then
    echo "Nothing was run. The pod is still on. Fix the settings and start again."
    exit 1
fi

if [ "$ON_FINISH" != keep ] && { [ -z "${RUNPOD_POD_ID:-}" ] || ! command -v runpodctl > /dev/null; }; then
    echo "WARNING: RUNPOD_POD_ID or the runpodctl tool is missing."
    echo "WARNING: THIS RUN CANNOT RELEASE THE POD BY ITSELF. Stop the pod by hand when it is done."
fi

# boto3 talks to the bucket. torch and torchvision come with the pod image.
pip install -q boto3 || { echo "Could not install boto3. Nothing was run. The pod is still on."; exit 1; }

# --- 2. Smoke run -------------------------------------------------------------
# A failure here keeps the pod on, so you can read the error and fix it.
echo "Smoke run: a tiny run that only checks that the code works. Do not read its numbers."
for CONFIG in "${CONFIGS[@]}"; do
    if ! python "$(script "$CONFIG")" --config "$CONFIG" --smoke; then
        echo "The smoke run of $CONFIG failed. No full run was started. The pod is still on."
        exit 1
    fi
done

# --- 4. What happens when the full run ends, for any reason -------------------
finish() {
    code=$?
    trap - EXIT INT TERM
    echo "The run ended with exit code $code. 0 means all went well. 124 means MAX_HOURS was reached."
    # Upload the log first. A failed upload must not block the release of the pod.
    # The log holds all configs of this call. Each config folder gets a copy.
    for CONFIG in "${CONFIGS[@]}"; do
        key="fade/$(git describe --tags --always)/$(basename "$CONFIG" .json)/run.log"
        python -c "from pu import storage; storage.upload('run.log', '$key')" \
            && echo "Log saved in the bucket as $key." \
            || echo "The log upload failed. The log stays on the pod disk as run.log."
    done
    case "$ON_FINISH" in
        keep)
            echo "ON_FINISH=keep: THE POD STAYS ON AND KEEPS BILLING."
            exit "$code" ;;
        terminate)
            echo "Deleting the pod and its disk."
            # New command name first, then the name used by older runpodctl versions.
            runpodctl pod delete "$RUNPOD_POD_ID" || runpodctl remove pod "$RUNPOD_POD_ID" ;;
        *)
            echo "Stopping the pod. The disk is kept, and it has a small cost while the pod is stopped."
            runpodctl pod stop "$RUNPOD_POD_ID" || runpodctl stop pod "$RUNPOD_POD_ID" ;;
    esac || echo "WARNING: THE RELEASE FAILED. THE POD IS STILL ON AND BILLING. Stop it by hand in the Runpod console."
    exit "$code"
}
trap finish EXIT
trap 'exit 130' INT TERM

# --- 3. Full run --------------------------------------------------------------
for CONFIG in "${CONFIGS[@]}"; do
    echo "Full run of $CONFIG starts. It ends after $MAX_HOURS hours at the latest. When all end: ON_FINISH=$ON_FINISH."
    # A failed config ends the whole call, so a later config does not build on a broken one.
    timeout "${MAX_HOURS}h" python "$(script "$CONFIG")" --config "$CONFIG" || exit $?
done
