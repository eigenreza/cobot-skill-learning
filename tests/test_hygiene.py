import json
import struct

from cobot.hygiene import _ignored, digest, metadata_issues, public_files, scan, term_matches


def record(key, text):
    return {"digest": digest(key, text), "tokens": len(text.split()), "severity": "error"}


def test_whole_words_and_case():
    key = bytes(range(32))
    rules = [record(key, "violet crane")]
    assert term_matches("VIOLET CRANE", key, rules)
    assert term_matches("violet   crane", key, rules)
    assert not term_matches("violet cranes", key, rules)
    assert not term_matches("ultraviolet crane", key, rules)


def test_wrong_key_does_not_match():
    rules = [record(b"alpha", "violet crane")]
    assert not term_matches("violet crane", b"beta", rules)


def test_ignore_directories_and_negation():
    rules = ["private/", "*.pt", "!models/small.pt"]
    assert _ignored("private/x.json", rules)
    assert _ignored("data/private/x.json", rules)
    assert not _ignored("private_notes.md", rules)
    assert _ignored("weights.pt", rules)
    assert not _ignored("models/small.pt", rules)


def test_external_exclusions(tmp_path):
    root = tmp_path / "tree"
    root.mkdir()
    (root / "private").mkdir()
    (root / "private" / "secret.txt").write_text("hidden")
    (root / "visible.txt").write_text("visible")
    exclusions = tmp_path / "exclude"
    exclusions.write_text("private/\n")
    assert [p.name for p in public_files(root, [exclusions])] == ["visible.txt"]


def test_missing_key_fails_closed(tmp_path):
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts/hygiene_terms.json").write_text(json.dumps({"key_check": "invalid"}))
    report = scan(tmp_path, None, [])
    assert report["errors"] == 1
    assert report["file_count"] == 0


def test_png_time_chunk_rejected(tmp_path):
    file = tmp_path / "test.png"
    file.write_bytes(b"\x89PNG\r\n\x1a\n" + struct.pack(">I", 7) + b"tIME" + bytes(11))
    assert metadata_issues(file) == ["image metadata"]


def test_restricted_text_detected_without_echo(tmp_path):
    key = bytes(range(32))
    (tmp_path / "scripts").mkdir()
    config = {"key_check": digest(key, "file-audit-check"),
              "records": [record(key, "violet crane")], "allowed_emails": []}
    (tmp_path / "scripts/hygiene_terms.json").write_text(json.dumps(config))
    secret = tmp_path / "audit.key"
    secret.write_text(key.hex())
    (tmp_path / ".gitignore").write_text("*.key\n")
    (tmp_path / "article.md").write_text("A VIOLET CRANE rests.")
    report = scan(tmp_path, secret, [])
    assert report["errors"] == 1
    assert "violet" not in json.dumps(report)


def test_verified_notice_requires_exact_content_and_rejects_private_values(tmp_path):
    import hashlib
    key = bytes(range(32))
    (tmp_path/"scripts").mkdir()
    notice = tmp_path/"notice.txt"
    notice.write_text("Copyright Example <author"+"@"+"example.org>\n", encoding="utf-8")
    config = {"key_check": digest(key, "file-audit-check"), "records": [], "allowed_emails": [],
              "verified_licenses": {"notice.txt": hashlib.sha256(notice.read_bytes()).hexdigest()}}
    configuration = tmp_path/"scripts/hygiene_terms.json"
    configuration.write_text(json.dumps(config))
    secret = tmp_path/"audit.key"
    secret.write_text(key.hex())
    (tmp_path/".gitignore").write_text("*.key\n")
    assert scan(tmp_path, secret, [])["errors"] == 0
    notice.write_text(notice.read_text()+"Extra content")
    assert scan(tmp_path, secret, [])["errors"] == 1
    notice.write_text("/"+"home"+"/private/value")
    config["verified_licenses"]["notice.txt"] = hashlib.sha256(notice.read_bytes()).hexdigest()
    configuration.write_text(json.dumps(config))
    assert scan(tmp_path, secret, [])["errors"] == 1
