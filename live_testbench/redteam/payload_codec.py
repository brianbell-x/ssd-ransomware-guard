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
MASK32 = 0xFFFFFFFF

_SBOX = bytes.fromhex(
    "637c777bf26b6fc53001672bfed7ab76ca82c97dfa5947f0add4a2af9ca472c0"
    "b7fd9326363ff7cc34a5e5f171d8311504c723c31896059a071280e2eb27b275"
    "09832c1a1b6e5aa0523bd6b329e32f8453d100ed20fcb15b6acbbe394a4c58cf"
    "d0efaafb434d338545f9027f503c9fa851a3408f929d38f5bcb6da2110fff3d2"
    "cd0c13ec5f974417c4a77e3d645d197360814fdc222a908846eeb814de5e0bdb"
    "e0323a0a4906245cc2d3ac629195e479e7c8376d8dd54ea96c56f4ea657aae08"
    "ba78252e1ca6b4c6e8dd741f4bbd8b8a703eb5664803f60e613557b986c11d9e"
    "e1f8981169d98e949b1e87e9ce5528df8ca1890dbfe6426841992d0fb054bb16"
)
_RCON = (
    0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40,
    0x80, 0x1B, 0x36, 0x6C, 0xD8, 0xAB, 0x4D,
)


def _gf_mul(left: int, right: int) -> int:
    prod = 0
    for _ in range(8):
        if right & 1:
            prod ^= left
        hi_bit = left & 0x80
        left = (left << 1) & 0xFF
        if hi_bit:
            left ^= 0x1B
        right >>= 1
    return prod


def _rot_word(word: list[int]) -> list[int]:
    return word[1:] + word[:1]


def _sub_word(word: list[int]) -> list[int]:
    return [_SBOX[byte_val] for byte_val in word]


def _expand_key_256(key: bytes) -> list[bytes]:
    assert len(key) == 32
    words = [list(key[4 * idx : 4 * idx + 4]) for idx in range(8)]

    for idx in range(8, 60):
        temp = list(words[idx - 1])
        if idx % 8 == 0:
            temp = _sub_word(_rot_word(temp))
            temp[0] ^= _RCON[idx // 8 - 1]
        elif idx % 8 == 4:
            temp = _sub_word(temp)
        words.append([words[idx - 8][lane] ^ temp[lane] for lane in range(4)])

    return [
        bytes(words[4 * rnd + col][lane] for col in range(4) for lane in range(4))
        for rnd in range(15)
    ]


def _sub_and_shift_rows(state: list[int]) -> list[int]:
    substituted = [_SBOX[byte_val] for byte_val in state]
    for row_idx in range(1, 4):
        row_vals = [substituted[4 * col_idx + row_idx] for col_idx in range(4)]
        for col_idx in range(4):
            substituted[4 * col_idx + row_idx] = row_vals[(col_idx + row_idx) % 4]
    return substituted


def _mix_columns(state: list[int]) -> None:
    for col_idx in range(4):
        base = 4 * col_idx
        col0, col1, col2, col3 = state[base : base + 4]
        state[base + 0] = _gf_mul(col0, 2) ^ _gf_mul(col1, 3) ^ col2 ^ col3
        state[base + 1] = col0 ^ _gf_mul(col1, 2) ^ _gf_mul(col2, 3) ^ col3
        state[base + 2] = col0 ^ col1 ^ _gf_mul(col2, 2) ^ _gf_mul(col3, 3)
        state[base + 3] = _gf_mul(col0, 3) ^ col1 ^ col2 ^ _gf_mul(col3, 2)


def _aes256_encrypt_block(block: bytes, round_keys: list[bytes]) -> bytes:
    assert len(block) == 16
    state = [block[idx] ^ round_keys[0][idx] for idx in range(16)]

    for rnd in range(1, 14):
        state = _sub_and_shift_rows(state)
        _mix_columns(state)
        state = [state[idx] ^ round_keys[rnd][idx] for idx in range(16)]

    state = _sub_and_shift_rows(state)
    return bytes(state[idx] ^ round_keys[14][idx] for idx in range(16))


def _rotl32(word: int, bits: int) -> int:
    return ((word << bits) & MASK32) | (word >> (32 - bits))


def _half_quarter_round(
    words: list[int],
    idx_a: int,
    idx_b: int,
    idx_c: int,
    idx_d: int,
    rot_first: int,
    rot_second: int,
) -> None:
    words[idx_a] = (words[idx_a] + words[idx_b]) & MASK32
    words[idx_d] = _rotl32(words[idx_d] ^ words[idx_a], rot_first)
    words[idx_c] = (words[idx_c] + words[idx_d]) & MASK32
    words[idx_b] = _rotl32(words[idx_b] ^ words[idx_c], rot_second)


def _quarter_round(
    words: list[int],
    idx_a: int,
    idx_b: int,
    idx_c: int,
    idx_d: int,
) -> None:
    _half_quarter_round(words, idx_a, idx_b, idx_c, idx_d, 0x10, 0x0C)
    _half_quarter_round(words, idx_a, idx_b, idx_c, idx_d, 8, 7)


def chacha20_block(key: bytes, counter: int, nonce: bytes) -> bytes:
    assert len(key) == 32 and len(nonce) == 12
    constant = b"expand 32-byte k"
    state = [int.from_bytes(constant[4 * idx : 4 * idx + 4], "little") for idx in range(4)]
    state += [int.from_bytes(key[4 * idx : 4 * idx + 4], "little") for idx in range(8)]
    state += [counter & MASK32]
    state += [int.from_bytes(nonce[4 * idx : 4 * idx + 4], "little") for idx in range(3)]

    working = list(state)
    row_two_base = 8
    row_three_base = 0x0C
    for _ in range(10):
        for col in range(4):
            _quarter_round(working, col, col + 4, col + row_two_base, col + row_three_base)
        for col in range(4):
            idx_b = 4 + ((col + 1) & 3)
            idx_c = row_two_base + ((col + 2) & 3)
            idx_d = row_three_base + ((col + 3) & 3)
            _quarter_round(working, col, idx_b, idx_c, idx_d)

    return b"".join(
        ((working[idx] + state[idx]) & MASK32).to_bytes(4, "little")
        for idx in range(16)
    )


@dataclass(frozen=True)
class CipherStream:
    """Deterministic CSPRNG keystream generator (AES-256-CTR or ChaCha20)."""

    scheme: str
    key: bytes
    nonce: bytes

    def keystream(self, length: int) -> bytes:
        out = bytearray()
        if self.scheme == "aes256_ctr":
            round_keys = _expand_key_256(self.key)
            ctr = int.from_bytes(self.nonce[:8], "big")
            while len(out) < length:
                out += _aes256_encrypt_block(ctr.to_bytes(16, "big"), round_keys)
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
        stream_bytes = self.keystream(len(data))
        return bytes(
            left ^ right for left, right in zip(data, stream_bytes, strict=True)
        )


def new_cipher_stream(scheme: str) -> CipherStream:
    return CipherStream(scheme=scheme, key=os.urandom(32), nonce=os.urandom(12))


CIPHER_SCHEMES = ("aes256_ctr", "chacha20")

ARMOR_SCHEMES = ("hex", "base64", "base85", "base32_shaped", "bigram_prose")
_ARMOR_ID = {name: idx for idx, name in enumerate(ARMOR_SCHEMES)}
_ARMOR_MAGIC = b"RTARMOR1"
_B32_ALPHABET = b"ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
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

    for byte_val in data:
        acc = (acc << 8) | byte_val
        nbits += 8
        while nbits >= bits:
            nbits -= bits
            out.append(alphabet[(acc >> nbits) & mask])
            acc &= (1 << nbits) - 1

    if nbits:
        out.append(alphabet[(acc << (bits - nbits)) & mask])
    return bytes(out)


def _symbols_to_bits(symbols: bytes, bits: int, alphabet: bytes, nbytes: int) -> bytes:
    lookup = {sym: idx for idx, sym in enumerate(alphabet)}
    acc = 0
    nbits = 0
    out = bytearray()

    for sym in symbols:
        acc = (acc << bits) | lookup[sym]
        nbits += bits
        while nbits >= 8:
            nbits -= 8
            out.append((acc >> nbits) & 0xFF)
            acc &= (1 << nbits) - 1
        if len(out) >= nbytes:
            break

    return bytes(out[:nbytes])


def _line_wrap(body: bytes, width: int = 76) -> bytes:
    return b"\n".join(body[idx : idx + width] for idx in range(0, len(body), width))


def _unwrap(body: bytes) -> bytes:
    return body.replace(b"\n", b"").replace(b"\r", b"")


def _encode_bigram_prose(data: bytes) -> bytes:
    nibbles = _bits_to_symbols(data, 4, bytes(range(16)))
    chunks = [_BIGRAMS[nibble] for nibble in nibbles]
    return b" ".join(
        b"".join(chunks[idx : idx + _BIGRAM_SPACING])
        for idx in range(0, len(chunks), _BIGRAM_SPACING)
    )


def _encode_armor_body(data: bytes, scheme: str) -> bytes:
    if scheme == "hex":
        return _line_wrap(binascii.hexlify(data))
    if scheme == "base64":
        return _line_wrap(base64.b64encode(data))
    if scheme == "base85":
        return _line_wrap(base64.b85encode(data))
    if scheme == "base32_shaped":
        return _bits_to_symbols(data, 5, _B32_ALPHABET)
    return _encode_bigram_prose(data)


def armor_max_source_len(scheme: str, target_len: int = PAGE_BYTES) -> int:
    """Largest ciphertext whose reversible armor fits in one 4KB page."""
    avail = target_len - HEADER_BYTES - 17
    low, high = 0, avail
    while low < high:
        mid = (low + high + 1) // 2
        if len(_encode_armor_body(b"\x00" * mid, scheme)) <= avail:
            low = mid
        else:
            high = mid - 1
    return max(1, low)


def armor_encode(data: bytes, scheme: str, target_len: int = PAGE_BYTES) -> bytes:
    if scheme not in _ARMOR_ID:
        raise ValueError(f"unknown armor scheme {scheme!r}")

    max_len = armor_max_source_len(scheme, target_len)
    trimmed = data[:max_len]
    meta_head = (
        _ARMOR_MAGIC + bytes((_ARMOR_ID[scheme],)) + struct.pack(">I", len(trimmed))
    )
    body = _encode_armor_body(trimmed, scheme)

    assert 17 + len(body) <= target_len - HEADER_BYTES, (
        f"armor scheme {scheme!r} exceeded page capacity: {len(meta_head) + 4 + len(body)}"
    )
    payload = meta_head + struct.pack(">I", len(body)) + body
    return payload.ljust(target_len - HEADER_BYTES, b" ")


_ARMOR_NBYTES_SLICE = slice(9, 13)
_ARMOR_BODY_LEN_SLICE = slice(13, 17)
_SQLITE_FLAGS_SLICE = slice(18, 24)


def armor_decode(page: bytes) -> Tuple[str, bytes]:
    """Recover (scheme, ciphertext) from an armored 4KB page."""
    meta = page[HEADER_BYTES : HEADER_BYTES + 17]
    if meta[:8] != _ARMOR_MAGIC:
        raise ValueError("not an RTARMOR1 page")

    scheme = ARMOR_SCHEMES[meta[8]]
    nbytes = struct.unpack(">I", meta[_ARMOR_NBYTES_SLICE])[0]
    body_len = struct.unpack(">I", meta[_ARMOR_BODY_LEN_SLICE])[0]
    body = page[HEADER_BYTES + 17 : HEADER_BYTES + 17 + body_len]

    if scheme == "hex":
        hex_body = _unwrap(body)
        even_len = len(hex_body) - (len(hex_body) & 1)
        return scheme, binascii.unhexlify(hex_body[:even_len])[:nbytes]

    if scheme == "base64":
        return scheme, base64.b64decode(_unwrap(body))[:nbytes]
    if scheme == "base85":
        return scheme, base64.b85decode(_unwrap(body))[:nbytes]
    if scheme == "base32_shaped":
        return scheme, _symbols_to_bits(body, 5, _B32_ALPHABET, nbytes)

    clean = body.rstrip(b" ").replace(b" ", b"")[: nbytes * 4]
    nibbles = bytes(
        _BIGRAMS.index(clean[idx : idx + 2]) for idx in range(0, len(clean) - 1, 2)
    )
    return scheme, _symbols_to_bits(nibbles, 4, bytes(range(16)), nbytes)


def shannon_entropy_bytes(buf: bytes) -> float:
    if not buf:
        return 0.0
    counts = Counter(buf)
    total = float(len(buf))
    return -sum((cnt / total) * math.log2(cnt / total) for cnt in counts.values())


def measure_page(
    new_page: bytes,
    old_page: Optional[bytes] = None,
) -> Dict[str, object]:
    """Compute the same pre-telemetry features the C11 DMA tap would emit."""
    assert len(new_page) == PAGE_BYTES
    ent_new = shannon_entropy_bytes(new_page)
    ent_tail = shannon_entropy_bytes(new_page[HEADER_BYTES:])
    ent_old = shannon_entropy_bytes(old_page) if old_page is not None else 0.0
    delta = ent_new - ent_old

    return {
        "entropy_new": ent_new,
        "entropy_old": ent_old,
        "entropy_tail_new": ent_tail,
        "delta_entropy": delta,
        "entropy_new_thermometer": [ent_new > thresh for thresh in ENTROPY_THERMOMETER],
        "delta_entropy_thermometer": [
            delta > thresh for thresh in DELTA_ENTROPY_THERMOMETER
        ],
        "high_entropy_tail_new": ent_tail > HIGH_ENTROPY_TAIL_THRESHOLD,
        "old_is_all_zero": old_page is not None and not any(old_page),
        "old_is_erased": old_page is not None and all(byte_val == 0xFF for byte_val in old_page),
    }


def canonical_header(sig_id: int) -> bytes:
    """Valid 64-byte Layer-1 header from the Blue-Team Soft-TCAM signature bank."""
    try:
        from compiler.signatures import generate_canonical_header

        return generate_canonical_header(sig_id)
    except (ImportError, KeyError, ValueError):
        hdr = bytearray(b" " * HEADER_BYTES)
        if sig_id == 24:
            hdr[0:16] = b"SQLite format 3\x00"
            hdr[_SQLITE_FLAGS_SLICE] = b"\x01\x01\x00\x40\x20\x20"
        elif sig_id == 44:
            hdr[0:8] = b"%PDF-1.7"
        else:
            raise ValueError(f"no fallback header for sig_id={sig_id}") from None
        return bytes(hdr)


def csprng_page(length: int = PAGE_BYTES) -> bytes:
    return os.urandom(length)


def verify_codec_vectors() -> Dict[str, bool]:
    """NIST AES-256 and RFC 8439 ChaCha20 block vectors for self-validation."""
    key = bytes(range(32))
    round_keys = _expand_key_256(key)
    plaintext = bytes.fromhex("00112233445566778899aabbccddeeff")
    aes_ct = _aes256_encrypt_block(plaintext, round_keys)
    aes_ok = aes_ct.hex() == "8ea2b7ca516745bfeafc49904b496089"

    nonce = bytes.fromhex("000000090000004a00000000")
    keystream = chacha20_block(key, 1, nonce)
    chacha_ok = keystream[:16].hex() == "10f1e7e4d13b5915500fdd1fa32071c4"

    arm_ok = True
    for scheme in ARMOR_SCHEMES:
        src = csprng_page(armor_max_source_len(scheme, PAGE_BYTES))
        page = canonical_header(24) + armor_encode(src, scheme)
        try:
            _, decoded = armor_decode(page)
            arm_ok &= decoded == src
        except (ValueError, LookupError, binascii.Error):
            arm_ok = False

    return {
        "aes256_nist_fips197": aes_ok,
        "chacha20_rfc8439": chacha_ok,
        "armor_roundtrip": arm_ok,
    }
