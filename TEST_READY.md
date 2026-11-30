# E2E Test Suite Ready (`TEST_READY.md`)

**Status:** `READY`  
**Track:** E2E Testing Track (`e2e_testing_track`)  
**Gate Verdict:** **PASS** (Iteration 2 — Reviewer 1 `APPROVE`, Reviewer 2 `APPROVE`, Challenger 1 `CONFIRMED`, Challenger 2 `CONFIRMED`, Forensic Auditor `CLEAN`)

## Suite Inventory
- **Infrastructure & Traceability Matrix**: [`TEST_INFRA.md`](TEST_INFRA.md) (30/30 `PROJECT.md` features mapped, 0 broken references)
- **Shared Fixtures & Helpers**: `tests/e2e/conftest.py`, `tests/e2e/helpers.py`
- **Total Collected Tests**: **93 opaque-box E2E tests** across 21 test modules (0 collection errors, 0 silent skips, 0 top-level heavy imports):
  - **Tier 1 (`-m tier1`)**: 6 modules, **38 tests** — Feature Coverage (all 30 features in `PROJECT.md`)
  - **Tier 2 (`-m tier2`)**: 6 modules, **36 tests** — Boundary, Corner, Stability, Negative & Security Cases
  - **Tier 3 (`-m tier3`)**: 3 modules, **12 tests** — Cross-Feature Pairwise Interactions (incl. subprocess-isolated `NUMBA_ENABLE_CUDASIM=1` parity)
  - **Tier 4 (`-m tier4`)**: 6 modules, **7 tests** — 6 Realistic Semiconductor SEM/EBI Real-World Workflows

## Calibrated CPU Budget & Hygiene
- **Calibrated Primary Electron Budget**: `~18,325–18,475 PEs` total across Tiers 1–4 (`<= 25,000 PEs`, designed for `< 2.5 min` on a 2-core CPU VM).
- **Security & Secret Hygiene**: `0` violations across `TEST_INFRA.md` and all 23 `tests/e2e/*.py` files (`scripts/check_secrets.py` exit 0).

## Quick Execution Commands (for M7 Integration)
```bash
# Collect-only check
.venv/bin/pytest tests/e2e --collect-only -q

# Run full E2E suite (Tiers 1–4)
.venv/bin/pytest tests/e2e -v

# Run by tier
.venv/bin/pytest tests/e2e -m tier1 -v
.venv/bin/pytest tests/e2e -m tier2 -v
.venv/bin/pytest tests/e2e -m tier3 -v
.venv/bin/pytest tests/e2e -m tier4 -v
```
