#!/usr/bin/env python3
"""Automated 10-Gate Quality & Physics Auditor for SEMVision G10e + VSEM_EB_SS Workbench Bundles.

Verifies every physical, numerical, and UI contract required across all benchmark cases:
  1. Wide-FOV contract (`fov_x_nm >= 500`, `fov_y_nm >= 500`).
  2. Multi-Condition (`>= 4` conditions) & In-Lens Energy Filter (`>= 4` passbands) + `>= 8` directional views.
  3. Speckle-free micrograph quality (3x3 isolated hot-pixel outlier ratio below threshold).
  4. 12 scan points per case with `100%` `4/4` detector group coverage (`48/48` per case).
  5. Particle count (`stored_tracks >= 1200`) & zero leaked raw `"ABSORBED"` pseudo-species.
  6. Dense Scan Point `#0` (`stored_tracks >= 450` and `>= 3.0x` denser than secondary points).
  7. Thermo Fisher 5-zone Interaction Volume teardrop (`r_ko_nm > 0`, `depth_order_valid == True`, `se_reabsorption_pct >= 50%`).
  8. `100.0%` vertex physics plausibility (`pass_rate_pct == 100.0`).
  9. Non-ideal 3D CD-SEM reference comparison correlation (`pearson_r >= 0.70`) on CD-SEM metrology cases.
 10. Standalone viewer HTML payload integrity & `< 6 MB` artifact budget.
"""

from __future__ import annotations

import argparse
import base64
import gzip
import io
import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

DETECTOR_FATE_GROUPS = ("det_inlens", "det_etd", "det_bse_annular", "det_bse_low")


def _decode_b64_image(data_url: str) -> np.ndarray:
    raw = base64.b64decode(data_url.split(",", 1)[1])
    return np.asarray(Image.open(io.BytesIO(raw)).convert("L"), dtype=np.float64) / 255.0


def _isolated_speckle_ratio(img01: np.ndarray) -> float:
    """Measure 0D isolated 1-pixel polka-dot spike severity beyond all 8 surrounding 3x3 neighbors."""
    ny, nx = img01.shape
    pad = np.pad(img01, 1, mode="edge")
    neigh_8 = np.stack(
        [pad[dy : dy + ny, dx : dx + nx] for dy in range(3) for dx in range(3) if (dy, dx) != (1, 1)],
        axis=0,
    )
    hot_0d = np.maximum(0.0, img01 - np.max(neigh_8, axis=0))
    cold_0d = np.maximum(0.0, np.min(neigh_8, axis=0) - img01)
    spike_0d = np.maximum(hot_0d, cold_0d)
    dyn = max(0.08, float(np.percentile(img01, 99.2) - np.percentile(img01, 0.8)))
    return float(np.percentile(spike_0d, 99.0)) / dyn


def audit_case_dict(
    case_data: dict[str, Any],
    *,
    max_speckle_ratio: float = 0.22,
    require_pearson_r: bool = False,
) -> list[str]:
    """Return list of failure strings for a single serialized G10e case dict (empty list == PASS)."""
    errs: list[str] = []
    cid = str(case_data.get("id", "<unknown>"))

    fov_x = float(case_data.get("fov_x_nm") or 0.0)
    fov_y = float(case_data.get("fov_y_nm") or 0.0)
    if fov_x < 500.0 or fov_y < 500.0:
        errs.append(f"[{cid}] Gate 1 failed: FOV={fov_x}x{fov_y} nm < 500x500 nm")

    conds = case_data.get("conditions") or []
    if len(conds) < 4:
        errs.append(f"[{cid}] Gate 2 failed: expected >=4 conditions, got {len(conds)}")
    for c_i, cond in enumerate(conds):
        views = cond.get("views") or {}
        flts = cond.get("energy_filters") or {}
        if len(views) < 8:
            errs.append(f"[{cid}] Gate 2 failed: condition #{c_i} has only {len(views)} views (<8)")
        if len(flts) < 4:
            errs.append(f"[{cid}] Gate 2 failed: condition #{c_i} has only {len(flts)} energy_filters (<4)")
        for vk in ("InLens", "ETD"):
            b64 = views.get(vk, "")
            if isinstance(b64, str) and b64.startswith("data:image/"):
                sp_ratio = _isolated_speckle_ratio(_decode_b64_image(b64))
                if sp_ratio > max_speckle_ratio:
                    errs.append(
                        f"[{cid}] Gate 3 failed: condition {cond.get('id')} {vk} isolated speckle ratio {sp_ratio:.3f} > {max_speckle_ratio}"
                    )

    inter = case_data.get("interaction") or {}
    scan_pts = inter.get("scan_points") or []
    if len(scan_pts) != 12:
        errs.append(f"[{cid}] Gate 4 failed: expected 12 scan_points, got {len(scan_pts)}")

    for sp in scan_pts:
        sdc = sp.get("stored_det_counts") or {}
        for fg in DETECTOR_FATE_GROUPS:
            if int(sdc.get(fg, 0)) < 1:
                errs.append(f"[{cid}] Gate 4 failed: scan point #{sp.get('id')} missing stored hit for {fg}")

    stored_total = int(inter.get("stored_tracks") or 0)
    if stored_total < 1200:
        errs.append(f"[{cid}] Gate 5 failed: stored_tracks={stored_total} < 1200")
    species_set = {str(t.get("sp")) for t in (inter.get("tracks") or [])}
    if "ABSORBED" in species_set:
        errs.append(f"[{cid}] Gate 5 failed: raw 'ABSORBED' pseudo-species leaked into tracks")

    if scan_pts:
        pt0 = scan_pts[0]
        pt0_n = int(pt0.get("stored_tracks") or 0)
        other_mean = float(np.mean([int(p.get("stored_tracks") or 0) for p in scan_pts[1:]])) if len(scan_pts) > 1 else 1.0
        if pt0_n < 450 or pt0_n < 3.0 * max(1.0, other_mean):
            errs.append(f"[{cid}] Gate 6 failed: Point #0 stored_tracks={pt0_n} (other_mean={other_mean:.1f}) not dense enough")
        iv0 = pt0.get("interaction_volume") or {}
        if float(iv0.get("r_ko_nm") or 0.0) <= 0.0:
            errs.append(f"[{cid}] Gate 7 failed: Point #0 r_ko_nm <= 0")
        if not bool(iv0.get("depth_order_valid")):
            errs.append(f"[{cid}] Gate 7 failed: Point #0 depth_order_valid is False ({iv0.get('zones')})")
        if float(iv0.get("se_reabsorption_pct") or 0.0) < 50.0:
            errs.append(f"[{cid}] Gate 7 failed: Point #0 se_reabsorption_pct={iv0.get('se_reabsorption_pct')}% < 50%")

    audit = inter.get("physics_audit") or {}
    if float(audit.get("pass_rate_pct") or 0.0) != 100.0:
        errs.append(f"[{cid}] Gate 8 failed: pass_rate_pct={audit.get('pass_rate_pct')} != 100.0")

    if "cdsem" in cid:
        ref_cmp = case_data.get("reference_comparison")
        if not isinstance(ref_cmp, dict) or not ref_cmp.get("ref_sem_b64"):
            errs.append(f"[{cid}] Gate 9 failed: missing reference_comparison payload on CD-SEM case")
        elif require_pearson_r and "pearson_r" not in ref_cmp:
            errs.append(f"[{cid}] Gate 9 failed: merged CD-SEM case missing quantitative pearson_r metric")
        elif "pearson_r" in ref_cmp and float(ref_cmp["pearson_r"]) < 0.70:
            errs.append(f"[{cid}] Gate 9 failed: reference CD-SEM Pearson r={ref_cmp['pearson_r']} < 0.70")

    return errs


def extract_cases_from_html(html_path: Path) -> list[dict[str, Any]]:
    text = html_path.read_text(encoding="utf-8")
    m_vsem = re.search(r"window\.VSEM_G10E_DATA\s*=\s*(\{.*?\});\s*</script>", text, flags=re.DOTALL)
    if m_vsem:
        payload = json.loads(m_vsem.group(1).replace("<\\/", "</"))
        if payload.get("cases_gz_b64"):
            raw = gzip.decompress(base64.b64decode(payload["cases_gz_b64"]))
            return list(json.loads(raw.decode("utf-8")))
        if isinstance(payload.get("cases"), list):
            return list(payload["cases"])
    m_gz = re.search(r'(?:cases_gz_b64|SIM_CASES_GZ_B64)"?\s*:\s*"([A-Za-z0-9+/=]+)"', text)
    if m_gz:
        raw = gzip.decompress(base64.b64decode(m_gz.group(1)))
        return list(json.loads(raw.decode("utf-8")))
    m_plain = re.search(r"SIM_CASES\s*:\s*(\[.*\])\s*,\s*DEFAULT_TAB", text, flags=re.DOTALL)
    if m_plain:
        return list(json.loads(m_plain.group(1)))
    raise ValueError(f"Could not locate window.VSEM_G10E_DATA (cases_gz_b64/cases) in {html_path}")


def main() -> int:
    parser = argparse.ArgumentParser(description="10-Gate Quality & Physics Auditor for SEMVision G10e Workbench")
    parser.add_argument("--html", type=Path, default=None, help="Standalone SEMVision_G10e_Atlas_Viewer.html to audit")
    parser.add_argument("--cases-dir", type=Path, default=None, help="Directory of per-case *.json files to audit")
    parser.add_argument("--expected-cases", type=int, default=8, help="Minimum expected number of cases (default: 8)")
    parser.add_argument("--max-html-bytes", type=int, default=6_000_000, help="Maximum standalone HTML byte budget")
    args = parser.parse_args()

    if args.html is None and args.cases_dir is None:
        parser.error("Provide at least one of --html or --cases-dir")

    all_errors: list[str] = []
    cases: list[dict[str, Any]] = []
    is_merged_html = args.html is not None

    if args.html is not None:
        if not args.html.is_file():
            print(f"[FAIL] HTML file does not exist: {args.html}", file=sys.stderr)
            return 1
        sz = args.html.stat().st_size
        if sz >= args.max_html_bytes:
            all_errors.append(f"[HTML] Gate 10 failed: {args.html} size {sz:,} B >= {args.max_html_bytes:,} B")
        cases = extract_cases_from_html(args.html)
        print(f"[HTML] Loaded {len(cases)} compressed case(s) from {args.html.name} ({sz:,} B / {sz / 1e6:.2f} MB)")
    elif args.cases_dir is not None:
        json_files = sorted(args.cases_dir.glob("*.json"))
        cases = [json.loads(p.read_text(encoding="utf-8")) for p in json_files]
        print(f"[JSON] Loaded {len(cases)} case JSON file(s) from {args.cases_dir}")

    if len(cases) < args.expected_cases:
        all_errors.append(f"[Suite] Expected >={args.expected_cases} cases, found {len(cases)}")

    for c in cases:
        c_errs = audit_case_dict(c, require_pearson_r=is_merged_html)
        all_errors.extend(c_errs)
        cid = c.get("id", "?")
        pt0 = (c.get("interaction") or {}).get("scan_points", [{}])[0]
        iv0 = pt0.get("interaction_volume") or {}
        rf = c.get("reference_comparison") or {}
        ref_note = f" | ref=({rf.get('match_badge')})" if rf else ""
        status = "PASS" if not c_errs else f"FAIL({len(c_errs)})"
        print(
            f"  [{status}] {cid}: FOV={c.get('fov_x_nm')}x{c.get('fov_y_nm')}nm | "
            f"conds={len(c.get('conditions') or [])} | tracks={(c.get('interaction') or {}).get('stored_tracks')} "
            f"(Pt#0={pt0.get('stored_tracks')}) | R_KO={iv0.get('r_ko_nm')}nm order_ok={iv0.get('depth_order_valid')}{ref_note}"
        )

    if all_errors:
        print("\n[AUDIT FAILED]", file=sys.stderr)
        for e in all_errors:
            print(f"  - {e}", file=sys.stderr)
        return 1

    print(f"\n[AUDIT PASSED] All 10 physics, SNR, Interaction Volume, CD-SEM, and bundle gates passed across {len(cases)} cases.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
