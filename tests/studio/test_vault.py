"""The key vault: encryption at rest, key handling, masking."""

import base64
import json
import os
import stat

import pytest

from polis.studio.vault import KEY_ENV, EnvVault, LocalVault, Secrets, VaultError, generate_key, mask

SECRET = "sk-proj-THISISASECRETKEY0123456789abcd"


@pytest.fixture(autouse=True)
def _no_env_key(monkeypatch):
    monkeypatch.delenv(KEY_ENV, raising=False)


def test_round_trip_and_encrypted_at_rest(tmp_path):
    v = LocalVault(tmp_path / "vault.json")
    v.put("conn_00000001", {"api_key": SECRET})
    assert v.get("conn_00000001") == {"api_key": SECRET}
    assert v.has("conn_00000001") and v.names() == ["conn_00000001"]
    raw = (tmp_path / "vault.json").read_bytes()
    assert SECRET.encode() not in raw
    assert b"THISISASECRET" not in raw
    assert b"conn_00000001" in raw          # entry names are visible, values are not
    # a second instance with the same key file reads it
    assert LocalVault(tmp_path / "vault.json").get("conn_00000001")["api_key"] == SECRET


def test_key_file_and_vault_file_are_private(tmp_path):
    v = LocalVault(tmp_path / "vault.json")
    v.put("a", {"api_key": SECRET})
    key_file = tmp_path / "vault.json.key"
    assert stat.S_IMODE(os.stat(key_file).st_mode) == 0o600
    assert stat.S_IMODE(os.stat(tmp_path / "vault.json").st_mode) == 0o600
    assert len(base64.urlsafe_b64decode(key_file.read_text().strip())) == 32
    # no temp files left behind by the atomic write
    assert sorted(p.name for p in tmp_path.iterdir()) == ["vault.json", "vault.json.key"]


def test_env_key_wins_and_no_key_file(tmp_path, monkeypatch):
    monkeypatch.setenv(KEY_ENV, generate_key())
    v = LocalVault(tmp_path / "vault.json")
    v.put("a", {"api_key": SECRET})
    assert not (tmp_path / "vault.json.key").exists()
    assert v.get("a")["api_key"] == SECRET
    monkeypatch.setenv(KEY_ENV, generate_key())        # a different key cannot read it
    with pytest.raises(VaultError) as e:
        LocalVault(tmp_path / "vault.json").get("a")
    assert SECRET not in str(e.value)


def test_bad_key_is_explained(tmp_path, monkeypatch):
    monkeypatch.setenv(KEY_ENV, "not-a-key")
    with pytest.raises(VaultError, match="32 bytes"):
        LocalVault(tmp_path / "vault.json")
    with pytest.raises(VaultError):
        LocalVault(tmp_path / "v2.json", key=b"short")


def test_entry_bound_to_its_name(tmp_path):
    v = LocalVault(tmp_path / "vault.json", key=generate_key())
    v.put("a", {"api_key": SECRET})
    doc = json.loads((tmp_path / "vault.json").read_text())
    doc["entries"]["b"] = doc["entries"]["a"]             # copy the ciphertext to another name
    (tmp_path / "vault.json").write_text(json.dumps(doc))
    with pytest.raises(VaultError):
        v.get("b")


def test_missing_delete_and_rotate(tmp_path):
    key = generate_key()
    v = LocalVault(tmp_path / "vault.json", key=key)
    with pytest.raises(KeyError):
        v.get("nope")
    v.delete("nope")                                       # no error
    v.put("a", {"api_key": SECRET})
    v.put("b", {"access_key_id": "AKIAEXAMPLE", "secret_access_key": "x" * 40})
    new = generate_key()
    v.rotate(new)
    assert LocalVault(tmp_path / "vault.json", key=new).get("b")["secret_access_key"] == "x" * 40
    with pytest.raises(VaultError):
        LocalVault(tmp_path / "vault.json", key=key).get("a")
    v.delete("a")
    assert not v.has("a") and v.has("b")


def test_secrets_never_in_repr(tmp_path):
    v = LocalVault(tmp_path / "vault.json")
    v.put("a", {"api_key": SECRET})
    s = v.get("a")
    assert isinstance(s, Secrets)
    assert SECRET not in repr(s) and SECRET not in str(s) and SECRET not in f"{s}"
    assert "sk-...abcd" in repr(s)
    assert SECRET not in repr(v)


def test_mask():
    assert mask(SECRET) == "sk-...abcd"
    assert mask("short") == "****"
    assert mask("123456789012345") == "****"            # under 16 characters: nothing shown
    assert mask("") == "" and mask(None) == ""
    m = mask("AKIAIOSFODNN7EXAMPLE")
    assert m == "AKI...MPLE"


def test_env_vault():
    env = EnvVault({"OPENAI_API_KEY": "sk-env-1234567890abcdef", "AWS_ACCESS_KEY_ID": "AKIA1",
                    "AWS_SECRET_ACCESS_KEY": "s3cr3t"})
    assert env.get("openai") == {"api_key": "sk-env-1234567890abcdef"}
    assert env.get("bedrock") == {"access_key_id": "AKIA1", "secret_access_key": "s3cr3t"}
    with pytest.raises(KeyError):
        env.get("anthropic")
    with pytest.raises(KeyError):
        env.get("ollama")                                  # no key_env
    with pytest.raises(PermissionError):
        env.put("openai", {"api_key": "x"})
