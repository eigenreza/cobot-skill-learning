"""Audit release files without storing private vocabulary in source code."""

from __future__ import annotations

import fnmatch
import hashlib
import hmac
import json
import os
from pathlib import Path
import re
import struct
import unicodedata


TOKEN = re.compile(r"[^\W_]+(?:[-'][^\W_]+)*", re.UNICODE)
DATE = re.compile(r"\b(?:19|20)\d{2}-\d{2}-\d{2}\b")
MONTH_DATE = re.compile(
    r"\b(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
    r"\s+(?:\d{1,2}(?:,\s+\d{4})?|\d{4})\b", re.I
)
LOCAL_PATH = re.compile(r"\b[A-Za-z]:[\\/]|/(?:home|Users|sessions)/", re.I)
EMAIL = re.compile(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}")
SECRET = re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{20,}|AKIA[A-Z0-9]{16}|"
                    r"sk-[A-Za-z0-9_-]{24,}|KGAT_[A-Za-z0-9_-]{20,})\b")
IP = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
TEXT_SUFFIXES = {".py", ".md", ".txt", ".json", ".toml", ".yaml", ".yml", ".xml",
                 ".mjcf", ".ts", ".tsx", ".js", ".mjs", ".css", ".html", ".sh",
                 ".ps1", ".cpp", ".h", ".hpp", ".csv", ".svg", ".lock"}


def normalize(text: str) -> str:
    return unicodedata.normalize("NFKC", text).casefold()


def digest(key: bytes, text: str) -> str:
    return hmac.new(key, normalize(text).encode(), hashlib.sha256).hexdigest()


def term_matches(text: str, key: bytes, records: list[dict]) -> list[dict]:
    normalized = normalize(text)
    tokens = list(TOKEN.finditer(normalized))
    by_length: dict[int, dict[str, dict]] = {}
    for record in records:
        by_length.setdefault(record["tokens"], {})[record["digest"]] = record
    hits = []
    for length, values in by_length.items():
        for i in range(len(tokens) - length + 1):
            start, end = tokens[i].start(), tokens[i + length - 1].end()
            phrase = re.sub(r"\s+", " ", normalized[start:end])
            matched = values.get(digest(key, phrase))
            if matched:
                hits.append({**matched, "offset": start})
    return hits


def _patterns(root: Path, extras: list[Path]) -> list[str]:
    lines = [".git/"]
    for file in [root / ".gitignore", *extras]:
        if file.exists():
            lines.extend(file.read_text(encoding="utf-8-sig").splitlines())
    return [line.strip() for line in lines if line.strip() and not line.startswith("#")]


def _ignored(relative: str, patterns: list[str], is_dir=False) -> bool:
    result = False
    parts = relative.strip("/").split("/")
    for item in patterns:
        reverse = item.startswith("!")
        pattern = item.lstrip("!")
        directory = pattern.endswith("/")
        anchored = pattern.startswith("/") or "/" in pattern.rstrip("/")
        pattern = pattern.strip("/")
        targets = [relative.strip("/")]
        if directory:
            targets = ["/".join(parts[:i]) for i in range(1, len(parts) + int(is_dir))]
        if not anchored:
            targets = [part for target in targets for part in target.split("/")]
        if any(fnmatch.fnmatchcase(target, pattern) for target in targets):
            result = not reverse
    return result


def public_files(root: Path, extras: list[Path]) -> list[Path]:
    patterns = _patterns(root, extras)
    files = []
    for directory, dirs, names in os.walk(root, followlinks=False):
        base = Path(directory)
        dirs[:] = [name for name in dirs
                   if not _ignored((base / name).relative_to(root).as_posix(), patterns, True)]
        for name in names:
            file = base / name
            if not _ignored(file.relative_to(root).as_posix(), patterns):
                files.append(file)
    return sorted(files)


def metadata_issues(file: Path) -> list[str]:
    suffix = file.suffix.lower()
    if suffix == ".png":
        raw = file.read_bytes()
        if raw[:8] != b"\x89PNG\r\n\x1a\n":
            return ["invalid image"]
        position = 8
        while position + 12 <= len(raw):
            size = struct.unpack(">I", raw[position:position + 4])[0]
            kind = raw[position + 4:position + 8]
            if kind in {b"tIME", b"tEXt", b"zTXt", b"iTXt", b"eXIf"}:
                return ["image metadata"]
            position += size + 12
    elif suffix in {".gif", ".jpg", ".jpeg", ".webp"}:
        from PIL import Image
        with Image.open(file) as im:
            if im.getexif() or any(k in im.info for k in ("comment", "xmp", "exif")):
                return ["image metadata"]
    elif suffix == ".onnx":
        import onnx
        model = onnx.load(file, load_external_data=False)
        strings = [model.producer_name, model.producer_version, model.doc_string,
                   model.graph.doc_string]
        strings.extend(p.key + " " + p.value for p in model.metadata_props)
        strings.extend(node.doc_string for node in model.graph.node)
        if any(strings):
            return ["model metadata must be empty"]
    elif suffix == ".pdf":
        from pypdf import PdfReader
        reader = PdfReader(file)
        meta: dict = dict(reader.metadata or {})
        if any(k in meta for k in ("/CreationDate", "/ModDate")) or reader.xmp_metadata:
            return ["document metadata"]
    elif suffix in {".mp4", ".webm", ".mov"}:
        import subprocess
        result = subprocess.run(["ffprobe", "-v", "quiet", "-print_format", "json",
                                 "-show_format", "-show_streams", str(file)],
                                capture_output=True, text=True, check=True)
        data = json.loads(result.stdout)
        entries = [data.get("format", {}), *data.get("streams", [])]
        for entry in entries:
            for name, value in entry.get("tags", {}).items():
                if "date" in name.lower() or "time" in name.lower() or DATE.search(str(value)):
                    return ["video metadata"]
    return []


def scan(root: Path, key_file: Path | None, extras: list[Path]) -> dict:
    root = root.resolve()
    findings = []
    def add(file, line, rule, severity="error"):
        findings.append({"file": file, "line": line, "rule": rule, "severity": severity})
    config = json.loads((root / "scripts/hygiene_terms.json").read_text(encoding="utf-8"))
    secret = key_file.read_text(encoding="utf-8").strip() if key_file else os.getenv("FILE_AUDIT_KEY", "")
    try:
        key = bytes.fromhex(secret)
    except ValueError:
        key = b""
    if not key or not hmac.compare_digest(digest(key, "file-audit-check"), config["key_check"]):
        add(".", 0, "valid audit key required")
        return {"file_count": 0, "total_bytes": 0, "errors": 1, "warnings": 0, "findings": findings}
    files = public_files(root, extras)
    hashes = {}
    for file in files:
        rel = file.relative_to(root).as_posix()
        if file.is_symlink():
            add(rel, 0, "symbolic link requires review")
            continue
        hashes[rel] = hashlib.sha256(file.read_bytes()).hexdigest()
        verified_license = config.get("verified_licenses", {}).get(rel) == hashes[rel]
        for hit in term_matches(rel, key, config["records"]):
            if hit["severity"] == "error":
                add(rel, 0, "restricted filename")
        try:
            for issue in metadata_issues(file):
                add(rel, 0, issue)
        except Exception:
            add(rel, 0, "metadata check could not complete")
        if file.suffix.lower() not in TEXT_SUFFIXES and file.name not in {"LICENSE", ".gitignore", "Makefile"}:
            continue
        try:
            content = file.read_text(encoding="utf-8-sig")
        except UnicodeError:
            add(rel, 0, "text encoding")
            continue
        for line_number, line in enumerate(content.splitlines(), 1):
            is_reference = rel == "docs/references.md" and line.lstrip().startswith("- ")
            if not verified_license and (chr(0x2014) in line or (chr(0x2013) in line and not is_reference)):
                add(rel, line_number, "punctuation")
            if not is_reference and not verified_license and (DATE.search(line) or MONTH_DATE.search(line)):
                add(rel, line_number, "calendar date")
            if LOCAL_PATH.search(line) or SECRET.search(line):
                add(rel, line_number, "private value")
            if not verified_license and IP.search(line) and rel not in {"web/package-lock.json", "requirements.lock"}:
                add(rel, line_number, "network address")
            for address in EMAIL.findall(line):
                if not verified_license and digest(key, address) not in config["allowed_emails"]:
                    add(rel, line_number, "email address")
            for hit in term_matches(line, key, config["records"]):
                if verified_license:
                    continue
                if hit.get("allowed_paths") and any(fnmatch.fnmatchcase(rel, p) for p in hit["allowed_paths"]):
                    continue
                if hit["severity"] == "warning" and file.suffix.lower() not in {".md", ".txt"}:
                    continue
                add(rel, line_number, "vocabulary " + hit["digest"][:10], hit["severity"])
        if file.suffix.lower() == ".md":
            prose = re.sub(r"```.*?```", "", content, flags=re.S)
            for paragraph in re.split(r"\n\s*\n", prose):
                sentences = re.split(r"(?<=[.!?])\s+", paragraph)
                if len(sentences) > 8:
                    add(rel, 0, "paragraph length", "warning")
                if any(len(sentence.split()) > 35 for sentence in sentences):
                    add(rel, 0, "sentence length", "warning")
                if paragraph.count(";") > 1 or re.search(r",\s+[^,]+,\s+and\s+", paragraph):
                    add(rel, 0, "sentence shape", "warning")
    errors = sum(item["severity"] == "error" for item in findings)
    return {"file_count": len(files), "total_bytes": sum(f.stat().st_size for f in files),
            "errors": errors, "warnings": len(findings) - errors,
            "findings": findings, "sha256": hashes}
