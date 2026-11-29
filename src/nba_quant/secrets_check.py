"""Scan files that git would commit for credentials before committing.

    python -m nba_quant.secrets_check          # exit 1 if anything suspicious is found

Checks tracked files plus untracked files that are not git-ignored, so a
staged-but-new file is covered too. Large binaries (parquet, joblib) are skipped.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

from nba_quant import PROJECT_ROOT

PATTERNS: dict[str, re.Pattern] = {
    "aws_access_key": re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    "private_key_block": re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |DSA |PGP )?PRIVATE KEY-----"),
    "github_token": re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{36}\b|\bgithub_pat_[A-Za-z0-9_]{40,}\b"),
    "slack_token": re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}\b"),
    "openai_or_anthropic_key": re.compile(r"\bsk-(?:ant-)?[A-Za-z0-9_-]{24,}\b"),
    "google_api_key": re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b"),
    "telegram_bot_token": re.compile(r"\b\d{8,10}:AA[0-9A-Za-z_-]{30,}\b"),
    "bearer_literal": re.compile(r"(?i)\bBearer\s+[A-Za-z0-9_-]{30,}\b"),
    "assigned_secret": re.compile(
        r"(?i)\b(?:api[_-]?key|secret|password|passwd|token|auth)\b\s*[:=]\s*['\"][^'\"\s]{12,}['\"]"),
}
FORBIDDEN_NAMES = re.compile(r"(^|/)(\.env(\..+)?|id_rsa|id_ed25519|.*\.pem|.*\.p12|credentials\.json)$")
SKIP_SUFFIXES = {".parquet", ".joblib", ".pkl", ".png", ".jpg", ".zip", ".gz"}
MAX_BYTES = 2_000_000


def candidate_files(root: Path = PROJECT_ROOT) -> list[str]:
    out = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard"],
                         cwd=root, capture_output=True, text=True, check=True).stdout
    return sorted({line.strip() for line in out.splitlines() if line.strip()})


def scan(root: Path = PROJECT_ROOT, files: list[str] | None = None) -> list[tuple[str, int, str]]:
    findings: list[tuple[str, int, str]] = []
    for rel in files if files is not None else candidate_files(root):
        if FORBIDDEN_NAMES.search(rel.replace("\\", "/")):
            findings.append((rel, 0, "forbidden_filename"))
            continue
        path = root / rel
        if path.suffix.lower() in SKIP_SUFFIXES or not path.is_file() or path.stat().st_size > MAX_BYTES:
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for lineno, line in enumerate(text.splitlines(), 1):
            for name, pat in PATTERNS.items():
                if pat.search(line):
                    findings.append((rel, lineno, name))
    return findings


def main() -> int:
    files = candidate_files()
    findings = scan(files=files)
    for rel, lineno, name in findings:
        print(f"POSSIBLE SECRET: {rel}:{lineno} [{name}]")
    print(f"secrets check: scanned {len(files)} files, {len(findings)} finding(s)")
    return 1 if findings else 0


if __name__ == "__main__":
    sys.exit(main())
