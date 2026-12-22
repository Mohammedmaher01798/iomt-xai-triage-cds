"""
Password hashing for the demo sign-in (salted scrypt, Python standard library only).

The password itself is never stored in the source code. Its hash comes from DEMO_PASSWORD_HASH in
medtriage-backend/.env (or the shell environment). To choose a password:

    python passwords.py        # asks for the password twice and writes DEMO_PASSWORD_HASH to .env

then restart the backend.
"""

from __future__ import annotations

import getpass
import hashlib
import hmac
import secrets
from pathlib import Path
from typing import Optional

ENV_KEY = "DEMO_PASSWORD_HASH"
ENV_PATH = Path(__file__).with_name(".env")
MIN_LENGTH = 8
_N, _R, _P = 2 ** 14, 8, 5  # about 16 MB of memory per check


def _scrypt(password: str, salt: bytes, n: int, r: int, p: int) -> bytes:
    return hashlib.scrypt(password.encode("utf-8"), salt=salt, n=n, r=r, p=p, dklen=32)


def hash_password(password: str) -> str:
    """'scrypt:n:r:p:<salt hex>:<hash hex>' with a new random salt."""
    salt = secrets.token_bytes(16)
    return f"scrypt:{_N}:{_R}:{_P}:{salt.hex()}:{_scrypt(password, salt, _N, _R, _P).hex()}"


def is_valid_hash(stored: Optional[str]) -> bool:
    parts = (stored or "").split(":")
    if len(parts) != 6 or parts[0] != "scrypt":
        return False
    try:
        return all(int(x) > 0 for x in parts[1:4]) and len(bytes.fromhex(parts[4])) >= 8 \
            and len(bytes.fromhex(parts[5])) == 32
    except ValueError:
        return False


def is_legacy_hash(stored: Optional[str]) -> bool:
    """Unsalted SHA-256 hex digest written by earlier versions of this prototype."""
    s = stored or ""
    return len(s) == 64 and all(c in "0123456789abcdef" for c in s)


def verify_password(password: str, stored: Optional[str]) -> bool:
    if is_valid_hash(stored):
        _, n, r, p, salt, digest = stored.split(":")
        return hmac.compare_digest(_scrypt(password, bytes.fromhex(salt), int(n), int(r), int(p)), bytes.fromhex(digest))
    if is_legacy_hash(stored):
        return hmac.compare_digest(hashlib.sha256(password.encode("utf-8")).hexdigest(), stored)
    return False


# Checked when the account does not exist, so an unknown ID takes as long as a wrong password.
DUMMY_HASH = hash_password(secrets.token_hex(16))


def write_env_hash(value: str, path: Path = ENV_PATH) -> None:
    """Set DEMO_PASSWORD_HASH in .env. Every other line is kept as it is."""
    raw = path.read_bytes().decode("utf-8-sig") if path.exists() else ""
    newline = "\r\n" if "\r\n" in raw else "\n"
    lines = [line for line in raw.splitlines() if line.split("=", 1)[0].strip() != ENV_KEY]
    path.write_bytes((newline.join(lines + [f"{ENV_KEY}={value}"]) + newline).encode("utf-8"))


def main() -> None:
    password = getpass.getpass(f"New demo password (at least {MIN_LENGTH} characters): ")
    if len(password) < MIN_LENGTH:
        raise SystemExit("Too short. Nothing was changed.")
    if password != getpass.getpass("Repeat the password: "):
        raise SystemExit("The two entries differ. Nothing was changed.")
    write_env_hash(hash_password(password))
    print(f"{ENV_KEY} was saved in {ENV_PATH.name}. Restart the backend to use the new password.")


if __name__ == "__main__":
    main()
