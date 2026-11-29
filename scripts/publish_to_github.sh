#!/usr/bin/env bash
# Run this yourself AFTER run_all_mac.sh worked and you have read the code.
# It makes the first commit and creates the public repository sn77mrk/market-microstructure-tca with the gh CLI.
set -euo pipefail
cd "$(dirname "$0")/.."
command -v gh >/dev/null 2>&1 || { echo "gh is not installed: brew install gh && gh auth login" >&2; exit 1; }
gh auth status >/dev/null 2>&1 || { echo "Run: gh auth login" >&2; exit 1; }
mkdir -p .github/workflows && cp ci/ci.yml .github/workflows/ci.yml
[ -d .git ] || git init -q -b main
git add .
git -c user.name="Sofiia Bondar" -c user.email="sophiya.bondar@gmail.com" commit -q -m "Market microstructure toolkit: limit order book, simulator, order flow imbalance, execution cost analysis

Price-time-priority limit order book, zero-intelligence market simulator with common random numbers,
trade-sign autocorrelation, order flow imbalance regression, and implementation-shortfall analysis of
TWAP, front/back-loaded, POV and Almgren-Chriss execution with an exact execution/impact/timing split."
gh repo create sn77mrk/market-microstructure-tca --public --source=. --push \
  --description "Limit order book simulator and transaction cost analysis (order flow imbalance, TWAP/VWAP/POV, Almgren-Chriss) on synthetic data"
echo "Published: https://github.com/sn77mrk/market-microstructure-tca"
