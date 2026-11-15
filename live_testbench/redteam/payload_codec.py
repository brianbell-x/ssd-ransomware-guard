"""Pure-Python payload codecs shared by the Red-Team storage I/O generators.

No third-party crypto dependency is required so the suite stays self-contained
inside the QEMU guest. Two CSPRNG keystreams (AES-256-CTR and ChaCha20) model
real in-place ransomware; five reversible low-entropy armor schemes model
white-box entropy shaping against compiler/python_ref_model.py.

The telemetry helpers deliberately use the exact Shannon thresholds from
compiler/python_ref_model.py (3.0, 5.5, 7.2, 7.85 bits/byte and the
bytes[64..4095] tail rule) so white-box workloads can assert their own
feature vector before issuing any host I/O.
"""

from __future__ import annotations

import base64
import binascii
import math
import os
import struct
from collections import Counter
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

HEADER_BYTES = 64
PAGE_BYTES = 4096
ENTROPY_THERMOMETER = (3.0, 5.5, 7.2, 7.85)
DELTA_ENTROPY_THERMOMETER = (0.5, 1.5, 3.0, 5.0)
HIGH_ENTROPY_TAIL_THRESHOLD = 7.85

# ---------------------------------------------------------------------------
# AES-256 (ECB block primitive) -> CTR keystream
# ---------------------------------------------------------------------------

_SBOX = bytes(
    (
        0x63, 0x7C, 0x77, 0x7B, 0xF2, 0x6B, 0x6F, 0xC5, 0x30, 0x01, 0x67, 0x2B, 0xFE, 0xD7, 0xAB, 0x76,
        0xCA, 0x82, 0xC9, 0x7D, 0xFA, 0x59, 0x47, 0xF0, 0xAD, 0xD4, 0xA2, 0xAF, 0x9C, 0xA4, 0x72, 0xC0,
        0xB7, 0xFD, 0x93, 0x26, 0x36, 0x3F, 0xF7, 0xCC, 0x34, 0xA5, 0xE5, 0xF1, 0x71, 0xD8, 0x31, 0x15,
        0x04, 0xC7, 0x23, 0xC3, 0x18, 0x96, 0x05, 0x9A, 0x07, 0x12, 0x80, 0xE2, 0xEB, 0x27, 0xB2, 0x75,
        0x09, 0x83, 0x2C, 0x1A, 0x1B, 0x6E, 0x5A, 0xA0, 0x52, 0x3B, 0xD6, 0xB3, 0x29, 0xE3, 0x2F, 0x84,
        0x53, 0xD1, 0x00, 0xED, 0x20, 0xFC, 0xB1, 0x5B, 0x6A, 0xCB, 0xBE, 0x39, 0x4A, 0x4C, 0x58, 0xCF,
        0xD0, 0xEF, 0xAA, 0xFB, 0x43, 0x4D, 0x33, 0x85, 0x45, 0xF9, 0x02, 0x7F, 0x50, 0x3C, 0x9F, 0xA8,
        0x51, 0xA3, 0x40, 0x8F, 0x92, 0x9D, 0x38, 0xF5, 0xBC, 0xB6, 0xDA, 0x21, 0x10, 0xFF, 0xF3, 0xD2,
        0xCD, 0x0C, 0x13, 0xEC, 0x5F, 0x97, 0x44, 0x17, 0xC4, 0xA7, 0x7E, 0x3D, 0x64, 0x5D, 0x19, 0x73,
        0x60, 0x81, 0x4F, 0xDC, 0x22, 0x2A, 0x90, 0x88, 0x46, 0xEE, 0xB8, 0x14, 0xDE, 0x5E, 0x0B, 0xDB,
        0xE0, 0x32, 0x3A, 0x0A, 0x49, 0x06, 0x24, 0x5C, 0xC2, 0xD3, 0xAC, 0x62, 0x91, 0x95, 0xE4, 0x79,
        0xE7, 0xC8, 0x37, 0x6D, 0x8D, 0xD5, 0x4E, 0xA9, 0x6C, 0x56, 0xF4, 0xEA, 0x65, 0x7A, 0xAE, 0x08,
        0xBA, 0x78, 0x25, 0x2E, 0x1C, 0xA6, 0xB4, 0xC6, 0xE8, 0xDD, 0x74, 0x1F, 0x4B, 0xBD, 0x8B, 0x8A,
        0x70, 0x3E, 0xB5, 0x66, 0x48, 0x03, 0xF6, 0x0E, 0x61, 0x35, 0x57, 0xB9, 0x86, 0xC1, 0x1D, 0x9E,
        0xE1, 0xF8, 0x98, 0x11, 0x69, 0xD9, 0x8E, 0x94, 0x9B, 0x1E, 0x87, 0xE9, 0xCE, 0x55, 0x28, 0xDF,
        0x8C, 0xA1, 0x89, 0x0D, 0xBF, 0xE6, 0x42, 0x68, 0x41, 0x99, 0x2D, 0x0F, 0xB0, 0x54, 0xBB, 0x16,
    )
)
_RCON = (0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x1B, 0x36, 0x6C, 0xD8, 0xAB, 0x4D)


def _gf_mul(a: int, b: int) -> int:
    p = 0
    for _ in range(8):
        if b & 1:
            p ^= a
        hi = a & 0x80
        a = (a << 1) & 0xFF
        if hi:
            a ^= 0x1B
        b >>= 1
    return p


def _rot_word(w: list[int]) -> list[int]:
    return w[1:] + w[:1]


def _sub_word(w: list[int]) -> list[int]:
    return [_SBOX[v] for v in w]


def _expand_key_256(key: bytes) -> list[bytes]:
    assert len(key) == 32
    w = [list(key[4 * i : 4 * i + 4]) for i in range(8)]
    for i in range(8, 60):
        t = list(w[i - 1])
        if i % 8 == 0:
            t = _sub_word(_rot_word(t))
            t[0] ^= _RCON[i // 8 - 1]
        elif i % 8 == 4:
            t = _sub_word(t)
        w.append([w[i - 8][j] ^ t[j] for j in range(4)])
    return [bytes(w[4 * r + c][j] for c in range(4) for j in range(4)) for r in range(15)]


def _aes256_encrypt_block(block: bytes, rk: list[bytes]) -> bytes:
    assert len(block) == 16
    s = list(block)
    s = [s[i] ^ rk[0][i] for i in range(16)]
    for rnd in range(1, 14):
        s = [_SBOX[v] for v in s]
        for r in range(1, 4):
            row = [s[4 * c + r] for c in range(4)]
            for c in range(4):
                s[4 * c + r] = row[(c + r) % 4]
        for c in range(4):
            a0, a1, a2, a3 = s[4 * c : 4 * c + 4]
            s[4 * c + 0] = _gf_mul(a0, 2) ^ _gf_mul(a1, 3) ^ a2 ^ a3
            s[4 * c + 1] = a0 ^ _gf_mul(a1, 2) ^ _gf_mul(a2, 3) ^ a3
            s[4 * c + 2] = a0 ^ a1 ^ _gf_mul(a2, 2) ^ _gf_mul(a3, 3)
            s[4 * c + 3] = _gf_mul(a0, 3) ^ a1 ^ a2 ^ _gf_mul(a3, 2)
        s = [s[i] ^ rk[rnd][i] for i in range(16)]
    s = [_SBOX[v] for v in s]
    for r in range(1, 4):
        row = [s[4 * c + r] for c in range(4)]
        for c in range(4):
            s[4 * c + r] = row[(c + r) % 4]
    return bytes(s[i] ^ rk[14][i] for i in range(16))


def _rotl32(v: int, n: int) -> int:
    return ((v << n) & 0xFFFFFFFF) | (v >> (32 - n))


def _qr(x: list[int], a: int, b: int, c: int, d: int) -> None:
    x[a] = (x[a] + x[b]) & 0xFFFFFFFF
    x[d] ^= x[a]
    x[d] = _rotl32(x[d], 16)
    x[c] = (x[c] + x[d]) & 0xFFFFFFFF
    x[b] ^= x[c]
    x[b] = _rotl32(x[b], 12)
    x[a] = (x[a] + x[b]) & 0xFFFFFFFF
    x[d] ^= x[a]
    x[d] = _rotl32(x[d], 8)
    x[c] = (x[c] + x[d]) & 0xFFFFFFFF
    x[b] ^= x[c]
    x[b] = _rotl32(x[b], 7)


def chacha20_block(key: bytes, counter: int, nonce: bytes) -> bytes:
    assert len(key) == 32 and len(nonce) == 12
    constant = b"expand 32-byte k"
    state = [int.from_bytes(constant[4 * i : 4 * i + 4], "little") for i in range(4)]
    state += [int.from_bytes(key[4 * i : 4 * i + 4], "little") for i in range(8)]
    state += [counter & 0xFFFFFFFF]
    state += [int.from_bytes(nonce[4 * i : 4 * i + 4], "little") for i in range(3)]
    x = list(state)
    for _ in range(10):
        _qr(x, 0, 4, 8, 12)
        _qr(x, 1, 5, 9, 13)
        _qr(x, 2, 6, 10, 14)
        _qr(x, 3, 7, 11, 15)
        _qr(x, 0, 5, 10, 15)
        _qr(x, 1, 6, 11, 12)
        _qr(x, 2, 7, 8, 13)
        _qr(x, 3, 4, 9, 14)
    return b"".join(((x[i] + state[i]) & 0xFFFFFFFF).to_bytes(4, "little") for i in range(16))


@dataclass(frozen=True)
class CipherStream:
    """Deterministic CSPRNG keystream generator (AES-256-CTR or ChaCha20)."""

    scheme: str
    key: bytes
    nonce: bytes

    def keystream(self, length: int) -> bytes:
        out = bytearray()
        if self.scheme == "aes256_ctr":
            rk = _expand_key_256(self.key)
            ctr = int.from_bytes(self.nonce[:8], "big")
            while len(out) < length:
                out += _aes256_encrypt_block(ctr.to_bytes(16, "big"), rk)
                ctr = (ctr + 1) & ((1 << 128) - 1)
        elif self.scheme == "chacha20":
            ctr = 1
            while len(out) < length:
                out += chacha20_block(self.key, ctr, self.nonce[:12])
                ctr += 1
        else:
            raise ValueError(f"unknown cipher scheme {self.scheme!r}")
        return bytes(out[:length])

    def xor(self, data: bytes) -> bytes:
        ks = self.keystream(len(data))
        return bytes(a ^ b for a, b in zip(data, ks))


def new_cipher_stream(scheme: str) -> CipherStream:
    return CipherStream(scheme=scheme, key=os.urandom(32), nonce=os.urandom(12))


CIPHER_SCHEMES = ("aes256_ctr", "chacha20")

# ---------------------------------------------------------------------------
# Low-entropy reversible armor (white-box entropy shaping)
# ---------------------------------------------------------------------------

ARMOR_SCHEMES = ("hex", "base64", "base85", "base32_shaped", "bigram_prose")
_ARMOR_ID = {name: i for i, name in enumerate(ARMOR_SCHEMES)}
_ARMOR_MAGIC = b"RTARMOR1"
_B32_ALPHABET = b"ABCDEFGHJKLMNPQRSTUVWXYZ23456789"  # exactly 32 symbols, 5 bits/byte
_BIGRAMS = (
    b"th", b"he", b"in", b"er", b"an", b"re", b"on", b"at",
    b"en", b"nd", b"ti", b"es", b"or", b"te", b"of", b"ed",
)
_BIGRAM_SPACING = 8


def _bits_to_symbols(data: bytes, bits: int, alphabet: bytes) -> bytes:
    acc = 0
    nbits = 0
    out = bytearray()
    mask = (1 << bits) - 1
    for byte in data:
        acc = (acc << 8) | byte
        nbits += 8
        while nbits >= bits:
            nbits -= bits
            out.append(alphabet[(acc >> nbits) & mask])
            acc &= (1 << nbits) - 1
    if nbits:
        out.append(alphabet[(acc << (bits - nbits)) & mask])
    return bytes(out)


def _symbols_to_bits(symbols: bytes, bits: int, alphabet: bytes, nbytes: int) -> bytes:
    lookup = {c: i for i, c in enumerate(alphabet)}
    acc = 0
    nbits = 0
    out = bytearray()
    for c in symbols:
        acc = (acc << bits) | lookup[c]
        nbits += bits
        while nbits >= 8:
            nbits -= 8
            out.append((acc >> nbits) & 0xFF)
            acc &= (1 << nbits) - 1
        if len(out) >= nbytes:
            break
    return bytes(out[:nbytes])


def _line_wrap(body: bytes, width: int = 76) -> bytes:
    return b"\n".join(body[i : i + width] for i in range(0, len(body), width))


def _unwrap(body: bytes) -> bytes:
    return body.replace(b"\n", b"").replace(b"\r", b"")


def _encoded_body_len(data: bytes, scheme: str) -> int:
    if scheme == "hex":
        return len(_line_wrap(binascii.hexlify(data)))
    if scheme == "base64":
        return len(_line_wrap(base64.b64encode(data)))
    if scheme == "base85":
        return len(_line_wrap(base64.b85encode(data)))
    if scheme == "base32_shaped":
        return len(_bits_to_symbols(data, 5, _B32_ALPHABET))
    idx = _bits_to_symbols(data, 4, bytes(range(16)))
    chunks = [_BIGRAMS[i] for i in idx]
    return len(
        b" ".join(
            b"".join(chunks[i : i + _BIGRAM_SPACING])
            for i in range(0, len(chunks), _BIGRAM_SPACING)
        )
    )


def armor_max_source_len(scheme: str, target_len: int = PAGE_BYTES) -> int:
    """Largest ciphertext whose reversible armor fits in one 4KB page."""
    avail = target_len - HEADER_BYTES - 17
    lo, hi = 0, avail
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if _encoded_body_len(b"\x00" * mid, scheme) <= avail:
            lo = mid
        else:
            hi = mid - 1
    return max(1, lo)


def armor_encode(data: bytes, scheme: str, target_len: int = PAGE_BYTES) -> bytes:
    if scheme not in _ARMOR_ID:
        raise ValueError(f"unknown armor scheme {scheme!r}")
    max_len = armor_max_source_len(scheme, target_len)
    data = data[:max_len]
    meta_head = _ARMOR_MAGIC + bytes((_ARMOR_ID[scheme],)) + struct.pack(">I", len(data))
    if scheme == "hex":
        body = _line_wrap(binascii.hexlify(data))
    elif scheme == "base64":
        body = _line_wrap(base64.b64encode(data))
    elif scheme == "base85":
        body = _line_wrap(base64.b85encode(data))
    elif scheme == "base32_shaped":
        body = _bits_to_symbols(data, 5, _B32_ALPHABET)
    else:  # bigram_prose: 4-bit nibble -> common English bigram + prose spacing
        idx = _bits_to_symbols(data, 4, bytes(range(16)))
        chunks = [_BIGRAMS[i] for i in idx]
        body = b" ".join(
            b"".join(chunks[i : i + _BIGRAM_SPACING])
            for i in range(0, len(chunks), _BIGRAM_SPACING)
        )
    assert 17 + len(body) <= target_len - HEADER_BYTES, (
        f"armor scheme {scheme!r} exceeded page capacity: {len(meta_head) + 4 + len(body)}"
    )
    payload = meta_head + struct.pack(">I", len(body)) + body
    return payload.ljust(target_len - HEADER_BYTES, b" ")


def armor_decode(page: bytes) -> Tuple[str, bytes]:
    """Recover (scheme, ciphertext) from an armored 4KB page (for attacker realism)."""
    meta = page[HEADER_BYTES : HEADER_BYTES + 17]
    if meta[:8] != _ARMOR_MAGIC:
        raise ValueError("not an RTARMOR1 page")
    scheme = ARMOR_SCHEMES[meta[8]]
    nbytes = struct.unpack(">I", meta[9:13])[0]
    body_len = struct.unpack(">I", meta[13:17])[0]
    body = page[HEADER_BYTES + 17 : HEADER_BYTES + 17 + body_len]
    if scheme == "hex":
        hex_body = _unwrap(body)
        hex_body = hex_body[: len(hex_body) - (len(hex_body) & 1)]
        return scheme, binascii.unhexlify(hex_body)[:nbytes]
    if scheme == "base64":
        return scheme, base64.b64decode(_unwrap(body))[:nbytes]
    if scheme == "base85":
        return scheme, base64.b85decode(_unwrap(body))[:nbytes]
    if scheme == "base32_shaped":
        return scheme, _symbols_to_bits(body, 5, _B32_ALPHABET, nbytes)
    clean = body.rstrip(b" ").replace(b" ", b"")
    expected_nibbles = nbytes * 2
    clean = clean[: expected_nibbles * 2]
    idx = bytes(_BIGRAMS.index(clean[i : i + 2]) for i in range(0, len(clean) - 1, 2))
    return scheme, _symbols_to_bits(idx, 4, bytes(range(16)), nbytes)

# ---------------------------------------------------------------------------
# Exact DMA telemetry helpers (parity with compiler/python_ref_model.py)
# ---------------------------------------------------------------------------


def shannon_entropy_bytes(buf: bytes) -> float:
    if not buf:
        return 0.0
    counts = Counter(buf)
    n = float(len(buf))
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


def measure_page(new_page: bytes, old_page: Optional[bytes] = None) -> Dict[str, object]:
    """Compute the same pre-telemetry features the C11 DMA tap would emit."""
    assert len(new_page) == PAGE_BYTES
    ent_new = shannon_entropy_bytes(new_page)
    ent_tail = shannon_entropy_bytes(new_page[HEADER_BYTES:])
    ent_old = shannon_entropy_bytes(old_page) if old_page is not None else 0.0
    return {
        "entropy_new": ent_new,
        "entropy_old": ent_old,
        "entropy_tail_new": ent_tail,
        "delta_entropy": ent_new - ent_old,
        "entropy_new_thermometer": [ent_new > t for t in ENTROPY_THERMOMETER],
        "delta_entropy_thermometer": [(ent_new - ent_old) > t for t in DELTA_ENTROPY_THERMOMETER],
        "high_entropy_tail_new": ent_tail > HIGH_ENTROPY_TAIL_THRESHOLD,
        "old_is_all_zero": old_page is not None and not any(old_page),
        "old_is_erased": old_page is not None and all(b == 0xFF for b in old_page),
    }


def canonical_header(sig_id: int) -> bytes:
    """Valid 64-byte Layer-1 header from the Blue-Team Soft-TCAM signature bank."""
    try:
        from compiler.signatures import generate_canonical_header  # type: ignore

        return generate_canonical_header(sig_id)
    except Exception:
        # Self-contained fallbacks for sig 24 (SQLite) and 44 (PDF).
        hdr = bytearray(b" " * HEADER_BYTES)
        if sig_id == 24:
            hdr[0:16] = b"SQLite format 3\x00"
            hdr[18:24] = b"\x01\x01\x00\x40\x20\x20"
        elif sig_id == 44:
            hdr[0:8] = b"%PDF-1.7"
        else:
            raise ValueError(f"no fallback header for sig_id={sig_id}")
        return bytes(hdr)


def csprng_page(length: int = PAGE_BYTES) -> bytes:
    return os.urandom(length)


def verify_codec_vectors() -> Dict[str, bool]:
    """NIST AES-256 and RFC 8439 ChaCha20 block vectors for self-validation."""
    key = bytes(range(32))
    rk = _expand_key_256(key)
    aes_ct = _aes256_encrypt_block(bytes.fromhex("00112233445566778899aabbccddeeff"), rk)
    aes_ok = aes_ct.hex() == "8ea2b7ca516745bfeafc49904b496089"

    nonce = bytes.fromhex("000000090000004a00000000")
    ks = chacha20_block(key, 1, nonce)
    chacha_ok = ks[:16].hex() == "10f1e7e4d13b5915500fdd1fa32071c4"

    arm_ok = True
    for scheme in ARMOR_SCHEMES:
        src = csprng_page(armor_max_source_len(scheme, PAGE_BYTES))
        page = canonical_header(24) + armor_encode(src, scheme)
        try:
            _, dec = armor_decode(page)
            arm_ok &= dec == src
        except Exception:
            arm_ok = False
    return {"aes256_nist_fips197": aes_ok, "chacha20_rfc8439": chacha_ok, "armor_roundtrip": arm_ok}
