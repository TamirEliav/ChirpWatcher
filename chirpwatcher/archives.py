"""Recordings inside .7z / .zip archives, read in place as if the archive were a folder.

A recording inside an archive has the *virtual path* ``<archive file>/<member path>``,
e.g. ``D:/data/bird_NG152.7z/bird_NG152/day9/x.wav``. Everything that reads audio
goes through :func:`source` (a real path, or the member's bytes), so the archive
never needs to be extracted.

7z is parsed here (no extra dependency): every coder chain the stdlib can decode
(LZMA, LZMA2, Delta, BCJ, Copy, Deflate, BZip2). A *non-solid* archive keeps each
file in its own block, so one member costs one seek and one small decompression.
Solid archives work too, but a member then costs decompressing its whole block
up to that member (the last decoded block is cached).
"""
from __future__ import annotations

import bz2
import io
import lzma
import os
import struct
import threading
import zlib
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

SUFFIXES = (".7z", ".zip")
_SIG7Z = b"7z\xbc\xaf\x27\x1c"


# ------------------------------------------------------------------ paths --
_split_cache: dict[str, Path | None] = {}


def split(path) -> tuple[Path, str] | None:
    """(archive file, member path with '/') if ``path`` points inside an archive, else None."""
    s = str(path)
    low = s.lower()
    if not any(x + "\\" in low or x + "/" in low for x in SUFFIXES):
        return None
    p = Path(s)
    parts = p.parts
    for i in range(len(parts) - 1, 0, -1):
        if not parts[i - 1].lower().endswith(SUFFIXES):
            continue
        arc = Path(*parts[:i])
        key = str(arc)
        if key not in _split_cache:
            _split_cache[key] = arc if arc.is_file() else None
        if _split_cache[key] is not None:
            return arc, "/".join(parts[i:])
    return None


def is_archive(path) -> bool:
    return str(path).lower().endswith(SUFFIXES) and os.path.isfile(path)


@dataclass
class Member:
    name: str            # '/'-separated path inside the archive
    size: int
    mtime: float         # seconds since epoch (archive mtime if the archive stores none)
    loc: tuple = ()      # format-specific location


@dataclass
class _Index:
    key: tuple
    kind: str
    members: dict[str, Member] = field(default_factory=dict)
    folders: list = field(default_factory=list)   # 7z: (pack offset, pack sizes, coder chain, unpack size)


_indexes: dict[str, _Index] = {}
_lock = threading.Lock()


def index(archive) -> _Index:
    """Parsed listing of an archive, cached while its size and mtime stay the same."""
    archive = str(archive)
    st = os.stat(archive)
    key = (st.st_size, st.st_mtime)
    with _lock:
        ix = _indexes.get(archive)
        if ix is not None and ix.key == key:
            return ix
        ix = _read_zip(archive, key) if archive.lower().endswith(".zip") else _read_7z(archive, key, st.st_mtime)
        _indexes[archive] = ix
        return ix


def members(archive) -> list[Member]:
    return list(index(archive).members.values())


def virtual(archive, member: str) -> str:
    return os.path.normpath(os.path.join(str(archive), *member.split("/")))


def stat(path) -> tuple[int, float]:
    """(size, mtime) of a real file or an archive member."""
    sp = split(path)
    if sp is None:
        st = os.stat(path)
        return st.st_size, st.st_mtime
    m = _member(*sp)
    return m.size, m.mtime


def _member(archive: Path, name: str) -> Member:
    ix = index(archive)
    m = ix.members.get(name)
    if m is None:
        low = name.lower()
        m = next((v for k, v in ix.members.items() if k.lower() == low), None)
    if m is None:
        raise FileNotFoundError(f"{name} not found in {archive}")
    return m


def read_bytes(path) -> bytes:
    sp = split(path)
    if sp is None:
        with open(path, "rb") as f:
            return f.read()
    archive, name = sp
    ix = index(archive)
    m = _member(archive, name)
    if ix.kind == "zip":
        return _zip_member(str(archive), m)
    return _7z_member(str(archive), ix, m)


def read_head(path, n: int) -> bytes:
    """The first ``n`` bytes of a file or archive member, decompressing only what that takes."""
    sp = split(path)
    if sp is None:
        with open(path, "rb") as f:
            return f.read(n)
    archive, name = sp
    ix = index(archive)
    m = _member(archive, name)
    if ix.kind == "zip":
        return _zip_member(str(archive), m, n)
    fi, off, size = m.loc
    pack_off, pack_sizes, chain, total = ix.folders[fi]
    if off or size != total:
        return read_bytes(path)[:n]
    with open(archive, "rb") as fh:
        fh.seek(pack_off)
        packed = fh.read(min(pack_sizes[0], n + n // 2 + 4096))
    return _decode(packed, chain, limit=min(n, size))[:n]


def source(path):
    """What to hand to soundfile / open(): the path itself, or a BytesIO of the archive member."""
    if split(path) is None:
        return str(path)
    return io.BytesIO(read_bytes(path))


def walk(root, exts=(".wav",), skip=(), recursive=True, expand=True):
    """Yield (path, size, mtime) for every recording under ``root``: real files,
    and members of archives found there (or ``root`` itself being an archive)."""
    exts = tuple(e.lower() for e in exts)
    skip = tuple(s.lower() for s in skip)

    def ok(name):
        n = name.lower()
        return n.endswith(exts) and not (skip and n.endswith(skip))

    def from_archive(a):
        try:
            for m in members(a):
                if ok(m.name):
                    yield virtual(a, m.name), m.size, m.mtime
        except Exception as err:
            print(f"[scan] cannot read archive {a}: {err}")

    root = str(root)
    if os.path.isfile(root):
        if root.lower().endswith(SUFFIXES):
            yield from from_archive(root)
        return
    sp = split(root)
    if sp is not None:  # a folder inside an archive
        prefix = sp[1].rstrip("/") + "/"
        for v, size, mtime in from_archive(sp[0]):
            if split(v)[1].startswith(prefix):
                yield v, size, mtime
        return

    def rec(d):
        try:
            with os.scandir(d) as it:
                entries = list(it)
        except OSError as err:
            print(f"[scan] cannot read {d}: {err}")
            return
        for e in entries:
            try:
                if e.is_dir(follow_symlinks=False):
                    if recursive:
                        yield from rec(e.path)
                elif ok(e.name):
                    st = e.stat()
                    yield e.path, st.st_size, st.st_mtime
                elif expand and e.name.lower().endswith(SUFFIXES):
                    yield from from_archive(e.path)
            except OSError:
                continue

    yield from rec(root)


def archive_mtime(path) -> float | None:
    """mtime of the archive file holding ``path`` (None for a real file)."""
    sp = split(path)
    return None if sp is None else os.stat(sp[0]).st_mtime


# -------------------------------------------------------------------- zip --
def _read_zip(archive: str, key) -> _Index:
    ix = _Index(key, "zip")
    import datetime as _dt
    with zipfile.ZipFile(archive) as z:
        for zi in z.infolist():
            if zi.is_dir():
                continue
            try:
                mt = _dt.datetime(*zi.date_time).timestamp()
            except (ValueError, OverflowError):
                mt = key[1]
            ix.members[zi.filename.replace("\\", "/")] = Member(
                zi.filename.replace("\\", "/"), zi.file_size, mt,
                (zi.header_offset, zi.compress_size, zi.compress_type, zi.flag_bits, zi.filename))
    return ix


def _zip_member(archive: str, m: Member, limit: int | None = None) -> bytes:
    off, csize, method, flags, orig = m.loc
    if flags & 1 or method not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
        with zipfile.ZipFile(archive) as z:  # encrypted or an unusual method: let zipfile do it
            return z.read(orig)[:limit]
    with open(archive, "rb") as f:
        f.seek(off)
        h = f.read(30)
        if h[:4] != b"PK\x03\x04":
            raise ValueError(f"bad zip local header for {m.name}")
        nlen, xlen = struct.unpack("<HH", h[26:30])
        f.seek(off + 30 + nlen + xlen)
        data = f.read(csize if limit is None else min(csize, limit + limit // 2 + 4096))
    if method == zipfile.ZIP_STORED:
        return data[:limit]
    return zlib.decompressobj(-15).decompress(data, m.size if limit is None else min(limit, m.size))


# --------------------------------------------------------------------- 7z --
class _R:
    def __init__(self, b: bytes):
        self.b, self.p = b, 0

    def byte(self) -> int:
        v = self.b[self.p]
        self.p += 1
        return v

    def take(self, n: int) -> bytes:
        v = self.b[self.p:self.p + n]
        self.p += n
        return v

    def num(self) -> int:
        first = self.byte()
        mask, v = 0x80, 0
        for i in range(8):
            if not first & mask:
                return v | ((first & (mask - 1)) << (8 * i))
            v |= self.byte() << (8 * i)
            mask >>= 1
        return v

    def u32(self) -> int:
        return struct.unpack("<I", self.take(4))[0]

    def u64(self) -> int:
        return struct.unpack("<Q", self.take(8))[0]

    def bits(self, n: int) -> list[bool]:
        out, mask, cur = [], 0, 0
        for _ in range(n):
            if mask == 0:
                cur, mask = self.byte(), 0x80
            out.append(bool(cur & mask))
            mask >>= 1
        return out

    def defined(self, n: int) -> list[bool]:
        return [True] * n if self.byte() else self.bits(n)


def _digests(r: _R, n: int):
    d = r.defined(n)
    for x in d:
        if x:
            r.u32()


def _folder(r: _R) -> dict:
    coders = []
    n_in = n_out = 0
    for _ in range(r.num()):
        flags = r.byte()
        cid = r.take(flags & 0x0F)
        ni, no = (r.num(), r.num()) if flags & 0x10 else (1, 1)
        props = r.take(r.num()) if flags & 0x20 else b""
        if flags & 0x80:
            raise ValueError("7z: alternative coder methods are not supported")
        coders.append({"id": cid, "in": n_in, "nin": ni, "out": n_out, "nout": no, "props": props})
        n_in += ni
        n_out += no
    binds = [(r.num(), r.num()) for _ in range(n_out - 1)]
    n_packed = n_in - len(binds)
    if n_packed == 1:
        bound_in = {b[0] for b in binds}
        packed = [next(i for i in range(n_in) if i not in bound_in)]
    else:
        packed = [r.num() for _ in range(n_packed)]
    return {"coders": coders, "binds": binds, "packed": packed, "n_out": n_out}


def _streams(r: _R) -> dict:
    s = {"pack_pos": 0, "pack_sizes": [], "folders": [], "unpack": [], "n_sub": None, "sub_sizes": None}
    while True:
        t = r.byte()
        if t == 0x00:
            return s
        if t == 0x06:  # PackInfo
            s["pack_pos"] = r.num()
            n = r.num()
            while True:
                u = r.byte()
                if u == 0x00:
                    break
                if u == 0x09:
                    s["pack_sizes"] = [r.num() for _ in range(n)]
                elif u == 0x0A:
                    _digests(r, n)
                else:
                    raise ValueError(f"7z: unexpected PackInfo property {u}")
        elif t == 0x07:  # UnPackInfo
            if r.byte() != 0x0B:
                raise ValueError("7z: expected folder list")
            nf = r.num()
            if r.byte():
                raise ValueError("7z: external folder list is not supported")
            s["folders"] = [_folder(r) for _ in range(nf)]
            if r.byte() != 0x0C:
                raise ValueError("7z: expected unpack sizes")
            s["unpack"] = [[r.num() for _ in range(f["n_out"])] for f in s["folders"]]
            while True:
                u = r.byte()
                if u == 0x00:
                    break
                if u == 0x0A:
                    s["folder_crc"] = r.defined(nf)
                    for x in s["folder_crc"]:
                        if x:
                            r.u32()
                else:
                    raise ValueError(f"7z: unexpected UnPackInfo property {u}")
        elif t == 0x08:  # SubStreamsInfo
            nf = len(s["folders"])
            n_sub = [1] * nf
            u = r.byte()
            if u == 0x0D:
                n_sub = [r.num() for _ in range(nf)]
                u = r.byte()
            sizes = []
            for i, f in enumerate(s["folders"]):
                total = _final_size(f, s["unpack"][i])
                if n_sub[i] == 0:
                    continue
                part = []
                if u == 0x09:
                    part = [r.num() for _ in range(n_sub[i] - 1)]
                part.append(total - sum(part))
                sizes.append(part)
            if u == 0x09:
                u = r.byte()
            while u != 0x00:
                if u == 0x0A:
                    fc = s.get("folder_crc") or [False] * nf
                    n_unknown = sum(k for i, k in enumerate(n_sub) if not (k == 1 and fc[i]))
                    _digests(r, n_unknown)
                else:
                    raise ValueError(f"7z: unexpected SubStreamsInfo property {u}")
                u = r.byte()
            s["n_sub"], s["sub_sizes"] = n_sub, sizes
        else:
            raise ValueError(f"7z: unexpected StreamsInfo property {t}")


def _final_size(f: dict, unpack: list[int]) -> int:
    bound_out = {b[1] for b in f["binds"]}
    main = next(i for i in range(f["n_out"]) if i not in bound_out)
    return unpack[main]


def _chain(f: dict, unpack: list[int]) -> list[dict]:
    """Coders from the final output back to the packed stream (single-stream chains only)."""
    if len(f["packed"]) != 1:
        raise ValueError("7z: multi-stream coders (BCJ2) are not supported")
    bound_out = {b[1] for b in f["binds"]}
    by_out = {c["out"]: c for c in f["coders"]}
    out = next(i for i in range(f["n_out"]) if i not in bound_out)
    chain = []
    while True:
        c = by_out[out]
        if c["nin"] != 1 or c["nout"] != 1:
            raise ValueError("7z: multi-stream coders are not supported")
        chain.append({"id": c["id"], "props": c["props"], "size": unpack[c["out"]]})
        b = next((b for b in f["binds"] if b[0] == c["in"]), None)
        if b is None:
            return chain
        out = b[1]


_COPY, _DELTA, _LZMA, _LZMA2 = b"\x00", b"\x03", b"\x03\x01\x01", b"\x21"
_BCJ = {b"\x03\x03\x01\x03": lzma.FILTER_X86, b"\x04": lzma.FILTER_X86, b"\x03\x03\x02\x05": lzma.FILTER_POWERPC,
        b"\x03\x03\x04\x01": lzma.FILTER_IA64, b"\x03\x03\x05\x01": lzma.FILTER_ARM,
        b"\x03\x03\x07\x01": lzma.FILTER_ARMTHUMB, b"\x03\x03\x08\x05": lzma.FILTER_SPARC}


def _decode(packed: bytes, chain: list[dict], limit: int | None = None) -> bytes:
    filters = []
    data = packed
    for c in reversed(chain):  # innermost (reads the packed stream) first
        cid, p = c["id"], c["props"]
        if cid == _COPY:
            continue
        if cid == _DELTA:
            filters.insert(0, {"id": lzma.FILTER_DELTA, "dist": (p[0] if p else 0) + 1})
        elif cid in _BCJ:
            filters.insert(0, {"id": _BCJ[cid]})
        elif cid == _LZMA2:
            d = p[0]
            ds = 0xFFFFFFFF if d >= 40 else (2 | (d & 1)) << (d // 2 + 11)
            filters.insert(0, {"id": lzma.FILTER_LZMA2, "dict_size": ds})
        elif cid == _LZMA:
            d = p[0]
            filters.insert(0, {"id": lzma.FILTER_LZMA1, "lc": d % 9, "lp": (d // 9) % 5, "pb": d // 45,
                               "dict_size": struct.unpack("<I", p[1:5])[0]})
        elif cid in (b"\x04\x01\x08",):  # Deflate
            data = _flush_lzma(data, filters, c["size"])
            filters = []
            data = zlib.decompressobj(-15).decompress(data, c["size"])
        elif cid in (b"\x04\x02\x02",):  # BZip2
            data = _flush_lzma(data, filters, c["size"])
            filters = []
            data = bz2.decompress(data)
        elif cid[:1] == b"\x06":
            raise ValueError("7z: encrypted archives are not supported")
        else:
            raise ValueError(f"7z: unsupported coder {cid.hex()}")
    size = chain[0]["size"] if limit is None else min(limit, chain[0]["size"])
    return _flush_lzma(data, filters, size)[:size]


def _flush_lzma(data: bytes, filters: list, size: int) -> bytes:
    if not filters:
        return data
    if filters[-1]["id"] not in (lzma.FILTER_LZMA1, lzma.FILTER_LZMA2):
        filters = filters + [{"id": lzma.FILTER_LZMA2, "dict_size": 1 << 16}]  # never reached in practice
    dec = lzma.LZMADecompressor(format=lzma.FORMAT_RAW, filters=filters)
    out = dec.decompress(data, max_length=size)
    return out[:size]


def _read_7z(archive: str, key, arc_mtime: float) -> _Index:
    ix = _Index(key, "7z")
    with open(archive, "rb") as fh:
        start = fh.read(32)
        if start[:6] != _SIG7Z:
            raise ValueError(f"{archive} is not a 7z archive")
        nh_off, nh_size = struct.unpack("<QQ", start[12:28])
        fh.seek(32 + nh_off)
        hdr = fh.read(nh_size)
        r = _R(hdr)
        t = r.byte()
        while t == 0x17:  # EncodedHeader: the real header is itself a packed stream
            s = _streams(r)
            f, unpack = s["folders"][0], s["unpack"][0]
            fh.seek(32 + s["pack_pos"])
            packed = fh.read(s["pack_sizes"][0])
            r = _R(_decode(packed, _chain(f, unpack)))
            t = r.byte()
        if t != 0x01:
            raise ValueError("7z: bad header")
        main = None
        names, empty, mtimes, n_files = [], [], [], 0
        while True:
            t = r.byte()
            if t == 0x00:
                break
            if t == 0x02:  # ArchiveProperties
                while r.byte():
                    r.take(r.num())
            elif t == 0x03:  # AdditionalStreamsInfo
                _streams(r)
            elif t == 0x04:
                main = _streams(r)
            elif t == 0x05:
                n_files = r.num()
                empty = [False] * n_files
                while True:
                    pt = r.byte()
                    if pt == 0x00:
                        break
                    size = r.num()
                    end = r.p + size
                    if pt == 0x0E:
                        empty = r.bits(n_files)
                    elif pt == 0x11:
                        if r.byte():
                            raise ValueError("7z: external names are not supported")
                        names = r.b[r.p:end].decode("utf-16-le").split("\x00")[:n_files]
                    elif pt == 0x14:
                        d = r.defined(n_files)
                        if r.byte():
                            raise ValueError("7z: external times are not supported")
                        mtimes = [(r.u64() / 1e7 - 11644473600.0) if x else None for x in d]
                    r.p = end
            else:
                raise ValueError(f"7z: unexpected header property {t}")
    if main is None:
        return ix
    pack_off = 32 + main["pack_pos"]
    psi = 0
    for fi, f in enumerate(main["folders"]):
        n = len(f["packed"])
        sizes = main["pack_sizes"][psi:psi + n]
        ix.folders.append((pack_off, sizes, _chain(f, main["unpack"][fi]), _final_size(f, main["unpack"][fi])))
        pack_off += sum(sizes)
        psi += n
    n_sub = main["n_sub"] or [1] * len(main["folders"])
    sub_sizes = main["sub_sizes"] or [[_final_size(f, u)] for f, u in zip(main["folders"], main["unpack"])]
    streams = []  # (folder, offset in folder, size) per non-empty file, in order
    si = 0
    for fi, k in enumerate(n_sub):
        if k == 0:
            continue
        off = 0
        for sz in sub_sizes[si]:
            streams.append((fi, off, sz))
            off += sz
        si += 1
    k = 0
    for i in range(n_files):
        if empty and empty[i]:
            continue  # folder or empty file
        name = names[i].replace("\\", "/") if i < len(names) else f"file{i}"
        loc = streams[k]
        k += 1
        mt = mtimes[i] if i < len(mtimes) and mtimes[i] is not None else arc_mtime
        ix.members[name] = Member(name, loc[2], mt, loc)
    return ix


_block_cache: dict = {}
_block_lock = threading.Lock()


def _7z_member(archive: str, ix: _Index, m: Member) -> bytes:
    fi, off, size = m.loc
    pack_off, pack_sizes, chain, total = ix.folders[fi]
    whole = off == 0 and size == total
    if not whole:
        with _block_lock:
            hit = _block_cache.get((archive, ix.key, fi))
        if hit is not None:
            return hit[off:off + size]
    with open(archive, "rb") as fh:
        fh.seek(pack_off)
        packed = fh.read(pack_sizes[0])
    if whole:
        return _decode(packed, chain)
    block = _decode(packed, chain)
    with _block_lock:
        _block_cache.clear()
        _block_cache[(archive, ix.key, fi)] = block
    return block[off:off + size]
