import json
import pytest
from cryptography.exceptions import InvalidSignature
from cobot.attestation import attest, verify_attestation
from cobot.hygiene import digest


def prepared(tmp_path):
    root = tmp_path/"tree"
    (root/"scripts").mkdir(parents=True)
    key = bytes(range(32))
    audit_key = tmp_path/"audit.key"
    audit_key.write_text(key.hex())
    (root/"scripts/hygiene_terms.json").write_text(json.dumps({"key_check": digest(key, "file-audit-check"), "records": [], "allowed_emails": []}))
    (root/"data.json").write_text('{"successes": 73}')
    attest(root, audit_key, tmp_path/"signing.key")
    return root


def test_signed_tree_verifies_and_rejects_changed_measurement(tmp_path):
    root = prepared(tmp_path)
    assert verify_attestation(root)["verified"]
    (root/"data.json").write_text('{"successes": 74}')
    with pytest.raises(ValueError, match="Files changed"):
        verify_attestation(root)


def test_added_file_and_forged_inventory_are_rejected(tmp_path):
    root = prepared(tmp_path)
    (root/"extra.txt").write_text("Extra content")
    with pytest.raises(ValueError, match="Files changed"):
        verify_attestation(root)
    path = root/"scripts/file_audit.json"
    signed = json.loads(path.read_text())
    signed["payload"]["audit"]["errors"] = 1
    path.write_text(json.dumps(signed))
    with pytest.raises(InvalidSignature):
        verify_attestation(root)
