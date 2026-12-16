"""
Tests for the encrypted-at-rest encodings store.

These tests exercise the AES-GCM round-trip and the legacy plaintext
migration.  They require the ``cryptography`` package and are skipped
gracefully when it is unavailable.
"""
from __future__ import annotations

import base64
import pickle
from pathlib import Path

import pytest

crypto = pytest.importorskip("cryptography", reason="cryptography not installed")

from app.core.secure_store import (  # noqa: E402
    EncodingsCipher,
    load_encodings,
    save_encodings,
)


class TestEncodingsCipher:
    def _key(self) -> bytes:
        return base64.urlsafe_b64decode(base64.urlsafe_b64encode(b"\x01" * 32))

    def test_round_trip(self):
        cipher = EncodingsCipher(self._key())
        data = {"encodings": [1, 2, 3], "names": ["Alice"], "person_ids": ["p1"]}
        blob = cipher.encrypt(data)
        assert cipher.is_encrypted(blob)
        assert cipher.decrypt(blob) == data

    def test_blob_has_magic_prefix(self):
        cipher = EncodingsCipher(self._key())
        blob = cipher.encrypt({"x": 1})
        assert blob.startswith(b"FAE1")

    def test_tampered_ciphertext_fails(self):
        cipher = EncodingsCipher(self._key())
        blob = bytearray(cipher.encrypt({"x": 1}))
        blob[-1] ^= 0xFF  # flip a bit
        with pytest.raises(Exception):
            cipher.decrypt(bytes(blob))

    def test_derive_key_from_base64(self):
        key = base64.urlsafe_b64encode(b"\x02" * 32).decode()
        assert EncodingsCipher.derive_key(key) == b"\x02" * 32

    def test_derive_key_from_passphrase_deterministic(self):
        k1 = EncodingsCipher.derive_key("my-secret-passphrase")
        k2 = EncodingsCipher.derive_key("my-secret-passphrase")
        assert k1 == k2
        assert len(k1) == 32

    def test_plaintext_rejected_as_encrypted(self):
        cipher = EncodingsCipher(self._key())
        plain = pickle.dumps({"x": 1})
        assert not cipher.is_encrypted(plain)
        with pytest.raises(ValueError):
            cipher.decrypt(plain)


class TestSaveAndLoad:
    def test_save_and_load_encrypted(self, tmp_path: Path):
        path = tmp_path / "encodings.pkl"
        data = {"encodings": [0.1, 0.2], "names": ["Bob"], "person_ids": ["p2"]}
        save_encodings(path, data)
        # On disk it must be encrypted (FAE1 magic), not a raw pickle
        assert path.read_bytes().startswith(b"FAE1")
        assert load_encodings(path) == data

    def test_legacy_plaintext_migrated(self, tmp_path: Path):
        path = tmp_path / "encodings.pkl"
        data = {"encodings": [9], "names": ["Carol"], "person_ids": ["p3"]}
        # Write a legacy plaintext pickle
        path.write_bytes(pickle.dumps(data))
        # Loading should return the data AND re-save encrypted
        loaded = load_encodings(path)
        assert loaded == data
        assert path.read_bytes().startswith(b"FAE1")
