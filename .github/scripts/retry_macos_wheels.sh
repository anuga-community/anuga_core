#!/usr/bin/env bash
# Start the macOS wheel job of a run again if it never got a machine:
#
#   retry_macos_wheels.sh <run id> [<last attempt>]
#
# Run by retry-macos-wheels.yml, which explains why. Waits, starts the job
# again, and waits until it has a machine or GitHub gives up once more; then
# starts retry-macos-wheels.yml for the next round. Does nothing if any job
# failed for another reason. Needs GH_TOKEN and REPO; WAIT is in seconds.
set -euo pipefail

id=$1 last=${2:-}
wait=${WAIT:-2700}

# The run as "<status> <conclusion> <attempt> <event> <branch>".
run() {
  gh api "repos/$REPO/actions/runs/$id" \
    --jq '[.status, .conclusion // "none", .run_attempt, .event, .head_branch] | join(" ")'
}

# "true" if the macOS job got no machine and nothing else went wrong.
missed() {
  gh api "repos/$REPO/actions/runs/$id/jobs?per_page=100" --jq '
    [.jobs[] | select(.conclusion != "success" and .conclusion != "skipped")]
    | length > 0 and all(.[]; (.name | contains("macos-latest"))
        and .conclusion == "cancelled" and (.runner_name // "") == "")'
}

read -r status conclusion attempt event branch <<< "$(run)"
if [ "$status $conclusion" != "completed failure" ] || [ "$(missed)" != true ]; then
  echo "Run $id ($status, $conclusion): not a missing macOS machine. Nothing to do."
  exit 0
fi
last=${last:-$((attempt + 11))}
if [ "$attempt" -ge "$last" ]; then
  echo "::warning title=macOS wheels::Run $id got no macOS machine in $attempt attempts. Giving up."
  exit 0
fi

echo "Attempt $attempt of run $id got no macOS machine. Next attempt in $((wait / 60)) minutes."
sleep "$wait"

if [ "$(run)" != "$status $conclusion $attempt $event $branch" ]; then
  echo "Run $id has been started again by someone else. Nothing to do."
  exit 0
fi
newest=$(gh api -X GET "repos/$REPO/actions/workflows/python-publish-pypi.yml/runs" \
           -f event="$event" -f branch="$branch" -f per_page=1 --jq '.workflow_runs[0].id')
if [ "$newest" != "$id" ]; then
  echo "Run $newest has taken the place of run $id. Nothing to do."
  exit 0
fi
gh run rerun "$id" --repo "$REPO" --failed
next=$((attempt + 1))

while true; do
  sleep 30
  read -r status conclusion attempt _ <<< "$(run || true)"
  [ "${attempt:-0}" -ge "$next" ] || continue     # not started yet
  [ "$status" != completed ] || break
  started=$(gh api "repos/$REPO/actions/runs/$id/jobs?per_page=100" --jq \
    '[.jobs[] | select((.name | contains("macos-latest")) and (.runner_name // "") != "")] | length' || echo 0)
  if [ "$started" != 0 ]; then
    echo "::notice title=macOS wheels::Attempt $attempt of run $id has a macOS machine."
    exit 0
  fi
done

if [ "$conclusion" = failure ] && [ "$(missed)" = true ]; then
  gh workflow run retry-macos-wheels.yml --repo "$REPO" -f run_id="$id" -f last_attempt="$last"
fi
