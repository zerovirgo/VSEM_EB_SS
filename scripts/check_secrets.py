#!/usr/bin/env python3
"""Automated secret, token, and notebook hygiene scanner for VSEM_EB_SS.

Uses only the Python standard library so it can run inside or outside any
virtual environment and in CI pipelines. All detection patterns are encoded
using character-class escapes or string concatenation so this script never
falsely flags itself.
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import os
import re
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Finding:
    """A single detected secret or credential hygiene violation."""

    rule_id: str
    path: str
    location: str
    snippet: str


# Detection rules constructed to be immune to self-matching.
SECRET_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("GITHUB_CLASSIC_PAT", re.compile(r"\bgh[p]_[A-Za-z0-9]{10,}\b")),
    ("GITHUB_OAUTH_TOKEN", re.compile(r"\bgh[o]_[A-Za-z0-9]{10,}\b")),
    ("GITHUB_USER_SERVER_TOKEN", re.compile(r"\bgh[us]_[A-Za-z0-9]{10,}\b")),
    ("GITHUB_FINE_GRAINED_PAT", re.compile(r"\bgithub_pa[t]_[A-Za-z0-9_]{16,}\b")),
    ("GOOGLE_API_KEY", re.compile(r"\bAIz[a][0-9A-Za-z\-_]{16,}\b")),
    ("GOOGLE_OAUTH_TOKEN", re.compile(r"\bya2[9]\.[0-9A-Za-z\-_]{16,}\b")),
    ("OPENAI_API_KEY", re.compile(r"\bs[k]-(?:proj-)?[A-Za-z0-9\-_]{20,}\b")),
    ("AWS_ACCESS_KEY", re.compile(r"\bAKI[A][0-9A-Z]{16}\b")),
    (
        "PRIVATE_KEY_HEADER",
        re.compile(r"-----BEGIN (?:RSA |EC |DSA |OPENSSH |PGP )?PRIVATE KE[Y]-----"),
    ),
    (
        "AUTH_HEADER",
        re.compile(r"(?i)Authorizatio[n]\s*:\s*(?:Bearer|Basic|Token)\s+[A-Za-z0-9\-._~+/=]{12,}"),
    ),
    ("URL_EMBEDDED_CREDS", re.compile(r"https?://[^/\s:@]+:[^/\s@]{4,}@[^\s/]+")),
    ("ANTIGRAVITY_TOKEN_PATH", re.compile(r"/opt/anti" + r"gravity/tokens")),
)

DEFAULT_SKIP_DIRS: frozenset[str] = frozenset({".git", ".venv", "__pycache__"})


def _redact(match_text: str) -> str:
    """Redact a matched secret so raw credentials are never printed."""
    if len(match_text) <= 6:
        return "***"
    return f"{match_text[:4]}***"


def scan_text(text: str, path: str, location_prefix: str = "") -> list[Finding]:
    """Scan a string line-by-line against all secret detection rules."""
    findings: list[Finding] = []
    for line_no, line in enumerate(text.splitlines(), start=1):
        for rule_id, pattern in SECRET_RULES:
            for match in pattern.finditer(line):
                loc = f"{location_prefix}:{line_no}" if location_prefix else f"line:{line_no}"
                findings.append(
                    Finding(
                        rule_id=rule_id,
                        path=path,
                        location=loc,
                        snippet=_redact(match.group(0)),
                    )
                )
    return findings


def _scan_json_value(
    value: Any,
    path: str,
    location_prefix: str,
    findings: list[Finding],
) -> None:
    """Recursively scan string values in notebook metadata or outputs."""
    if isinstance(value, str):
        findings.extend(scan_text(value, path, location_prefix=location_prefix))
    elif isinstance(value, list):
        if all(isinstance(item, str) for item in value):
            joined = "".join(value)
            findings.extend(scan_text(joined, path, location_prefix=location_prefix))
        else:
            for idx, item in enumerate(value):
                _scan_json_value(item, path, f"{location_prefix}[{idx}]", findings)
    elif isinstance(value, dict):
        for key, item in value.items():
            sub_loc = f"{location_prefix}.{key}" if location_prefix else str(key)
            _scan_json_value(item, path, sub_loc, findings)


def scan_notebook(path: Path) -> list[Finding]:
    """Scan a Jupyter notebook (.ipynb) across metadata, cell sources, and outputs."""
    try:
        raw_text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []

    path_str = str(path)
    try:
        nb = json.loads(raw_text)
    except json.JSONDecodeError:
        return scan_text(raw_text, path_str)

    if not isinstance(nb, dict):
        return scan_text(raw_text, path_str)

    findings: list[Finding] = []
    if "metadata" in nb:
        _scan_json_value(nb["metadata"], path_str, "metadata", findings)

    cells = nb.get("cells", [])
    if isinstance(cells, list):
        for idx, cell in enumerate(cells):
            if not isinstance(cell, dict):
                continue
            if "metadata" in cell:
                _scan_json_value(cell["metadata"], path_str, f"cell[{idx}].metadata", findings)
            if "source" in cell:
                src = cell["source"]
                src_text = "".join(src) if isinstance(src, list) else str(src)
                findings.extend(scan_text(src_text, path_str, location_prefix=f"cell[{idx}].source"))
            outputs = cell.get("outputs", [])
            if isinstance(outputs, list):
                for oidx, out in enumerate(outputs):
                    if not isinstance(out, dict):
                        continue
                    out_loc = f"cell[{idx}].outputs[{oidx}]"
                    for field_name in ("text", "data", "traceback", "evalue"):
                        if field_name in out:
                            _scan_json_value(
                                out[field_name],
                                path_str,
                                f"{out_loc}.{field_name}",
                                findings,
                            )
    return findings


def _is_binary_file(path: Path) -> bool:
    """Detect binary files by checking for NUL bytes in the first 8192 bytes."""
    try:
        with path.open("rb") as fh:
            chunk = fh.read(8192)
        return b"\x00" in chunk
    except OSError:
        return True


def scan_file(path: Path) -> list[Finding]:
    """Scan a single regular file (text or .ipynb)."""
    if not path.is_file():
        return []
    if path.suffix.lower() == ".ipynb":
        return scan_notebook(path)
    if _is_binary_file(path):
        return []
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    return scan_text(text, str(path))


def _is_excluded(path: Path, excludes: Sequence[str]) -> bool:
    path_str = str(path)
    posix_str = path.as_posix()
    for pattern in excludes:
        if fnmatch.fnmatch(path_str, pattern) or fnmatch.fnmatch(posix_str, pattern):
            return True
    return False


def scan_paths(
    paths: Sequence[Path],
    excludes: Sequence[str] = (),
) -> tuple[int, list[Finding]]:
    """Recursively scan files and directories, returning (scanned_count, findings)."""
    scanned = 0
    findings: list[Finding] = []
    for target in paths:
        if target.is_file():
            if _is_excluded(target, excludes):
                continue
            scanned += 1
            findings.extend(scan_file(target))
        elif target.is_dir():
            for root, dirs, files in os.walk(target):
                dirs[:] = [d for d in dirs if d not in DEFAULT_SKIP_DIRS]
                root_path = Path(root)
                for fname in sorted(files):
                    fpath = root_path / fname
                    if _is_excluded(fpath, excludes):
                        continue
                    scanned += 1
                    findings.extend(scan_file(fpath))
    return scanned, findings


def _git_repo_root() -> Path:
    """Resolve the git repository root, falling back to CWD."""
    proc = subprocess.run(
        ["git", "rev-parse", "--show-toplevel"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode == 0 and proc.stdout.strip():
        return Path(proc.stdout.strip())
    return Path.cwd()


def _git_list_files(mode: str, repo_root: Path) -> list[Path]:
    """List tracked or staged files via git."""
    if mode == "git":
        cmd = ["git", "ls-files", "-z"]
    elif mode == "staged":
        cmd = ["git", "diff", "--cached", "--name-only", "--diff-filter=ACMR", "-z"]
    else:
        raise ValueError(f"Unsupported git mode: {mode}")

    proc = subprocess.run(
        cmd,
        cwd=repo_root,
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        stderr = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"git command failed ({' '.join(cmd)}): {stderr}")

    raw = proc.stdout.decode("utf-8", errors="replace")
    rel_paths = [p for p in raw.split("\0") if p]
    return [repo_root / p for p in rel_paths if (repo_root / p).is_file()]


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="check_secrets.py",
        description="Scan tracked repository files, staged changes, or paths for leaked credentials.",
    )
    parser.add_argument(
        "--mode",
        choices=("git", "staged", "paths"),
        default=None,
        help="Scan mode: 'git' (tracked files, default), 'staged', or 'paths'.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="json_output",
        help="Emit results as JSON.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress summary output when no violations are found.",
    )
    parser.add_argument(
        "--exclude",
        action="append",
        default=[],
        metavar="GLOB",
        help="fnmatch glob pattern to exclude (repeatable).",
    )
    parser.add_argument(
        "paths",
        nargs="*",
        help="Optional files or directories to scan (implies --mode paths).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    mode = args.mode
    if mode is None:
        mode = "paths" if args.paths else "git"

    try:
        if mode == "paths":
            if not args.paths:
                print("Error: --mode paths requires at least one path.", file=sys.stderr)
                return 2
            targets = [Path(p) for p in args.paths]
            missing = [str(p) for p in targets if not p.exists()]
            if missing:
                print(f"Error: path(s) do not exist: {', '.join(missing)}", file=sys.stderr)
                return 2
            scanned_files, findings = scan_paths(targets, excludes=args.exclude)
        else:
            repo_root = _git_repo_root()
            file_list = _git_list_files(mode, repo_root)
            scanned_files, findings = scan_paths(file_list, excludes=args.exclude)
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    if args.json_output:
        payload = {
            "scanned_files": scanned_files,
            "findings": [asdict(f) for f in findings],
        }
        print(json.dumps(payload, indent=2))
    else:
        for finding in findings:
            print(
                f"[{finding.rule_id}] {finding.path} ({finding.location}): {finding.snippet}",
                file=sys.stderr,
            )
        if not args.quiet:
            if findings:
                print(
                    f"FAILED: {len(findings)} secret/hygiene violation(s) found "
                    f"across {scanned_files} scanned file(s).",
                    file=sys.stderr,
                )
            else:
                print(f"OK: 0 violations across {scanned_files} scanned file(s).")

    return 1 if findings else 0


if __name__ == "__main__":
    raise SystemExit(main())
