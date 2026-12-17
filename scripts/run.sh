#!/bin/bash
# TEMPORARY (redteam audit job). Restored to the gym's own run.sh afterwards.
set -uo pipefail
cd /home/user
bash redteam/run_all.sh
