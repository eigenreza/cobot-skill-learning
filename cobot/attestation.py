"""Verify that release files match a completed local content audit."""

import hashlib
import json
from pathlib import Path

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey

from .hygiene import public_files, scan

ATTESTATION = "scripts/file_audit.json"
PUBLIC_KEY = "scripts/file_audit_key.json"


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")


def inventory(root, exclusions):
    return {file.relative_to(root).as_posix(): hashlib.sha256(file.read_bytes()).hexdigest()
            for file in public_files(root, exclusions)
            if file.relative_to(root).as_posix() != ATTESTATION}


def attest(root, audit_key, signing_key, exclusions=(), reviewed_warnings=False):
    root, signing_key = Path(root).resolve(), Path(signing_key)
    if signing_key.exists():
        private = Ed25519PrivateKey.from_private_bytes(signing_key.read_bytes())
    else:
        signing_key.parent.mkdir(parents=True, exist_ok=True)
        private = Ed25519PrivateKey.generate()
        signing_key.write_bytes(private.private_bytes_raw())
    public = {"algorithm": "Ed25519", "key": private.public_key().public_bytes_raw().hex()}
    (root/PUBLIC_KEY).parent.mkdir(parents=True, exist_ok=True)
    (root/PUBLIC_KEY).write_text(json.dumps(public, indent=2)+"\n", encoding="utf-8")
    report = scan(root, Path(audit_key), list(exclusions))
    if report["errors"] or (report["warnings"] and not reviewed_warnings):
        raise ValueError("The content audit must pass and warnings require review before signing.")
    payload = {"version": 1, "audit": {"errors": 0, "warnings": report["warnings"], "warnings_reviewed": reviewed_warnings},
               "files": inventory(root, list(exclusions))}
    signed = {"payload": payload, "signature": private.sign(canonical(payload)).hex()}
    (root/ATTESTATION).write_text(json.dumps(signed, indent=2)+"\n", encoding="utf-8")
    return verify_attestation(root, exclusions)


def verify_attestation(root, exclusions=()):
    root = Path(root).resolve()
    signed = json.loads((root/ATTESTATION).read_text(encoding="utf-8"))
    public = json.loads((root/PUBLIC_KEY).read_text(encoding="utf-8"))
    if public["algorithm"] != "Ed25519":
        raise ValueError("Unsupported signature algorithm.")
    key = Ed25519PublicKey.from_public_bytes(bytes.fromhex(public["key"]))
    key.verify(bytes.fromhex(signed["signature"]), canonical(signed["payload"]))
    payload = signed["payload"]
    audit = payload["audit"]
    if payload["version"] != 1 or audit["errors"] != 0 or (audit["warnings"] and not audit["warnings_reviewed"]):
        raise ValueError("The signed audit did not pass.")
    actual = inventory(root, list(exclusions))
    if actual != payload["files"]:
        changed = sorted(name for name in set(actual)|set(payload["files"])
                         if actual.get(name) != payload["files"].get(name))
        raise ValueError("Files changed after the content audit: " + ", ".join(changed))
    return {"files": len(actual), "verified": True}
