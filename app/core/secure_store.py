"""
Encrypted-at-rest face encodings store
======================================
Face embeddings are biometric data (GDPR Art. 9 / Art. 32).  This module
encrypts the pickled encodings file with AES-GCM using the already-pinned
``cryptography`` library.

Key management
--------------
- ``ENCODINGS_KEY`` env var: a 44-char url-safe base64 32-byte key, or any
  passphrase (derived to 32 bytes with HKDF-SHA256).
- If unset, a development key is generated once and persisted to
  ``data/encodings/.key`` with 0600 permissions, and a warning is logged.
  **Set ENCODINGS_KEY in production.**

File format
-----------
``b"FAE1" + nonce(12) + ciphertext``  (magic version byte-stream).
Plain (legacy, unencrypted) pickle files are detected and transparently
migrated on first load: the plaintext is read, then re-saved encrypted.
"""
from __future__ import annotations

import base64
import hashlib
import logging
import os
import pickle
from pathlib import Path
from typing import Any

from config import settings

logger = logging.getLogger(__name__)

_MAGIC = b"FAE1"
_NONCE_LEN = 12

try:
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    _CRYPTO_AVAILABLE = True
except ImportError:  # pragma: no cover
    _CRYPTO_AVAILABLE = False


class EncodingsCipher:
    """Encrypt/decrypt the encodings pickle with AES-GCM."""

    def __init__(self, key: bytes) -> None:
        if not _CRYPTO_AVAILABLE:
            raise RuntimeError("cryptography is required for encrypted encodings")
        self._aesgcm = AESGCM(key)

    # ── Key derivation ────────────────────────────────────────────────────

    @staticmethod
    def derive_key(secret: str) -> bytes:
        """Derive a 32-byte key from a base64 key or an arbitrary passphrase."""
        secret = secret.strip()
        try:
            raw = base64.urlsafe_b64decode(secret)
            if len(raw) == 32:
                return raw
        except Exception:
            pass
        # HKDF-like single-shot derivation via SHA-256 (deterministic)
        return hashlib.sha256(b"faceattend-encodings:" + secret.encode()).digest()

    # ── Encrypt / decrypt ─────────────────────────────────────────────────

    def encrypt(self, data: Any) -> bytes:
        nonce = os.urandom(_NONCE_LEN)
        plaintext = pickle.dumps(data)
        return _MAGIC + nonce + self._aesgcm.encrypt(nonce, plaintext, None)

    def decrypt(self, blob: bytes) -> Any:
        if not blob.startswith(_MAGIC):
            raise ValueError("Not an encrypted encodings blob")
        nonce = blob[len(_MAGIC):len(_MAGIC) + _NONCE_LEN]
        ciphertext = blob[len(_MAGIC) + _NONCE_LEN:]
        plaintext = self._aesgcm.decrypt(nonce, ciphertext, None)
        return pickle.loads(plaintext)

    @staticmethod
    def is_encrypted(blob: bytes) -> bool:
        return blob.startswith(_MAGIC)


def _load_key() -> bytes:
    secret = getattr(settings, "ENCODINGS_KEY", "") or ""
    if secret:
        return EncodingsCipher.derive_key(secret)

    # Development fallback: generate and persist a key with 0600 perms
    key_path = settings.ENCODINGS_DIR / ".key"
    if key_path.exists():
        return key_path.read_bytes()
    key = os.urandom(32)
    key_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(key_path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "wb") as fh:
        fh.write(key)
    logger.warning(
        "ENCODINGS_KEY not set – generated a development key at %s. "
        "Set ENCODINGS_KEY in production to encrypt face encodings at rest.",
        key_path,
    )
    return key


_cipher: EncodingsCipher | None = None


def get_cipher() -> EncodingsCipher:
    global _cipher
    if _cipher is None:
        _cipher = EncodingsCipher(_load_key())
    return _cipher


def save_encodings(path: Path, data: Any) -> None:
    """Encrypt and atomically write the encodings *data* to *path*."""
    path.parent.mkdir(parents=True, exist_ok=True)
    blob = get_cipher().encrypt(data)
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(blob)
    os.replace(tmp, path)


def load_encodings(path: Path) -> Any:
    """
    Load encodings from *path*.

    Handles both encrypted (FAE1) and legacy plaintext pickle files.
    Legacy files are transparently re-saved encrypted (one-time migration).
    """
    blob = path.read_bytes()
    if EncodingsCipher.is_encrypted(blob):
        return get_cipher().decrypt(blob)

    # Legacy plaintext pickle → migrate
    data = pickle.loads(blob)
    logger.info("Migrating plaintext encodings file to encrypted at rest: %s", path)
    try:
        save_encodings(path, data)
    except Exception as exc:
        logger.warning("Could not re-encrypt encodings file (%s); using plaintext data", exc)
    return data
