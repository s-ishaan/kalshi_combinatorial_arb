#!/usr/bin/env bash
# ==============================================================================
# Runs everything in sequence:
#   1. Unit tests
#   2. Synthetic fixture replay (1-minute snapshots, not Kalshi data)
#   3. Synthetic FOMC benchmark and capacity curve
#   4. Live scan of open Kalshi events (public API, read-only; needs network)
# ==============================================================================

set -e
cd "$(dirname "$0")"

# Use the repo's virtual environment if it exists, else the system python3.
if [ -x .venv/bin/python ]; then
  PYTHON=.venv/bin/python
else
  PYTHON=python3
fi

BOLD="\033[1m"
CYAN="\033[36m"
YELLOW="\033[33m"
RESET="\033[0m"

echo -e "${BOLD}${CYAN}======================================================================${RESET}"
echo -e "${BOLD}${CYAN}  MUTUALLY EXCLUSIVE BASKET ARBITRAGE ENGINE - FULL RUN (${PYTHON})${RESET}"
echo -e "${BOLD}${CYAN}======================================================================${RESET}"

echo -e "\n${BOLD}${YELLOW}[STEP 1/4] Unit tests...${RESET}"
"$PYTHON" -m unittest discover -s tests -p "test_*.py" -v

echo -e "\n${BOLD}${YELLOW}[STEP 2/4] Synthetic fixture replay (SP500 brackets, 1-minute snapshots)...${RESET}"
"$PYTHON" main.py --mode replay

echo -e "\n${BOLD}${YELLOW}[STEP 3/4] Synthetic FOMC benchmark and capacity curve...${RESET}"
"$PYTHON" main.py --mode benchmark

echo -e "\n${BOLD}${YELLOW}[STEP 4/4] Live scan of open Kalshi events (read-only)...${RESET}"
"$PYTHON" main.py --mode live

echo -e "\n${BOLD}${CYAN}Done.${RESET}\n"
