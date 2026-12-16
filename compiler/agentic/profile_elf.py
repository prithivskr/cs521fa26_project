"""Stdlib reader for the per-PE ELF files that ``cslc`` writes.

Only what the profiler needs: section headers, symbols, the Cerebras fabric
note and the PE rectangle that Cerebras ELFs encode in a loadable segment's
``p_paddr``. The rectangle encoding is not published; the decoding below was
checked against ``cs_readelf -r`` for SDK 2.10.1 single-PE segments
(origin = y * fabric_width + x in bits 40 and up, width in bits 20-39, height
in bits 0-19). A segment whose decoded rectangle falls outside the fabric is
reported as undecodable instead of being guessed.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re
import struct

SHT_SYMTAB, SHT_NOTE, SHT_NOBITS = 2, 7, 8
SHF_ALLOC = 0x2
PT_LOAD, PT_NOTE = 1, 4
STT_OBJECT, STT_FUNC = 1, 2

# Allocated sections that live in PE RAM, by class. Everything else that is
# allocated (queue, router, switch and interrupt configuration images) is
# memory-mapped configuration and is reported separately.
MEMORY_CLASSES = {
    ".text": "code",
    ".task_table": "task_table",
    ".data": "data",
    ".data.lo": "data",
    ".data.hi": "data",
    ".rodata": "data",
    ".bss": "bss",
}

# Symbol name prefixes emitted by the SDK runtime, memcpy or the compiler.
RUNTIME_PREFIXES = ("sys_mod.", "__dsr", "trampoline.", "task_table.", ".", "@", "$$",
                    "switch.table", "__ashl", "__ashr", "__lshr", "__mul", "__div", "__udiv",
                    "__mod", "__umod", "__task_table")


# Arrays addressed through DSDs are emitted as `$$csl_base_address$$<n>$$<name>`.
_DSD_BASE = re.compile(r"^\$\$csl_base_address\$\$\d+\$\$")


class ElfError(ValueError):
    pass


@dataclass(frozen=True)
class Section:
    name: str
    type: int
    flags: int
    addr: int
    size: int

    @property
    def allocated(self) -> bool:
        return bool(self.flags & SHF_ALLOC)

    @property
    def cls(self) -> str:
        return MEMORY_CLASSES.get(self.name, "config")


@dataclass(frozen=True)
class Symbol:
    name: str
    type: int
    bind: int
    section: str | None
    value: int
    size: int

    @property
    def source_name(self) -> str:
        """Name without the DSD base-address decoration."""
        return _DSD_BASE.sub("", self.name)

    @property
    def runtime(self) -> bool:
        return self.source_name.startswith(RUNTIME_PREFIXES)


@dataclass
class Elf:
    path: Path
    fabric: tuple[int, int] | None
    sections: list[Section]
    symbols: list[Symbol]
    pes: list[tuple[int, int]]  # physical coordinates this ELF loads to
    undecoded_segments: int = 0
    scatter_segments: int = 0
    warnings: list[str] = field(default_factory=list)

    def functions(self) -> list[Symbol]:
        """Sized FUNC symbols in ascending address order."""
        return sorted((s for s in self.symbols if s.type == STT_FUNC and s.size > 0),
                      key=lambda s: s.value)


def _cstr(data: bytes, offset: int) -> str:
    end = data.find(b"\0", offset)
    if end < 0:
        raise ElfError("unterminated string")
    return data[offset:end].decode("utf-8", "replace")


def read_elf(path: Path) -> Elf:
    data = path.read_bytes()
    if data[:4] != b"\x7fELF":
        raise ElfError(f"{path.name}: not an ELF file")
    if data[5] != 1:
        raise ElfError(f"{path.name}: big-endian ELF is not supported")
    if data[4] == 2:
        hdr, ph, sh, sym = "<HHIQQQIHHHHHH", "<IIQQQQQQ", "<IIQQQQIIQQ", "<IBBHQQ"
    elif data[4] == 1:
        hdr, ph, sh, sym = "<HHIIIIIHHHHHH", "<IIIIIIII", "<IIIIIIIIII", "<IIIBBH"
    else:
        raise ElfError(f"{path.name}: unknown ELF class {data[4]}")
    try:
        (_, _, _, _, phoff, shoff, _, _, phentsize, phnum, shentsize, shnum,
         shstrndx) = struct.unpack_from(hdr, data, 16)
        raw_sections = [struct.unpack_from(sh, data, shoff + i * shentsize) for i in range(shnum)]
        raw_segments = [struct.unpack_from(ph, data, phoff + i * phentsize) for i in range(phnum)]
    except struct.error as e:
        raise ElfError(f"{path.name}: truncated ELF ({e})") from None
    if data[4] == 2:
        segments = [(t, off, vaddr, paddr, filesz, memsz)
                    for t, _flags, off, vaddr, paddr, filesz, memsz, _align in raw_segments]
    else:
        segments = [(t, off, vaddr, paddr, filesz, memsz)
                    for t, off, vaddr, paddr, filesz, memsz, _flags, _align in raw_segments]
    if not 0 <= shstrndx < len(raw_sections):
        raise ElfError(f"{path.name}: bad section name table index")
    names_off = raw_sections[shstrndx][4]
    sections = []
    for s in raw_sections:
        name_off, typ, flags, addr, off, size = s[:6]
        sections.append(Section(_cstr(data, names_off + name_off), typ, flags, addr, size))
    symbols: list[Symbol] = []
    entsize = struct.calcsize(sym)
    for index, s in enumerate(raw_sections):
        if s[1] != SHT_SYMTAB:
            continue
        off, size, link = s[4], s[5], s[6]
        strtab_off = raw_sections[link][4]
        for i in range(size // entsize):
            if data[4] == 2:
                name, info, _other, shndx, value, sz = struct.unpack_from(sym, data, off + i * entsize)
            else:
                name, value, sz, info, _other, shndx = struct.unpack_from(sym, data, off + i * entsize)
            symbols.append(Symbol(_cstr(data, strtab_off + name), info & 0xF, info >> 4,
                                  sections[shndx].name if 0 < shndx < len(sections) else None,
                                  value, sz))
    fabric = None
    for t, off, _vaddr, _paddr, filesz, _memsz in segments:
        if t == PT_NOTE:
            fabric = fabric or _fabric_note(data[off:off + filesz])
    elf = Elf(path, fabric, sections, symbols, [])
    pes: set[tuple[int, int]] = set()
    for t, _off, _vaddr, paddr, filesz, memsz in segments:
        if t != PT_LOAD:
            continue
        if filesz > memsz:
            elf.scatter_segments += 1
        rect = decode_rectangle(paddr, fabric)
        if rect is None:
            elf.undecoded_segments += 1
            continue
        x, y, w, h = rect
        pes.update((x + i, y + j) for i in range(w) for j in range(h))
    elf.pes = sorted(pes, key=lambda p: (p[1], p[0]))
    if elf.undecoded_segments:
        elf.warnings.append(f"{elf.undecoded_segments} loadable segments with undecodable PE rectangle")
    if elf.scatter_segments:
        elf.warnings.append(f"{elf.scatter_segments} scatter segments; per-PE chunk layout not decoded")
    return elf


def _fabric_note(note: bytes) -> tuple[int, int] | None:
    pos = 0
    while pos + 12 <= len(note):
        namesz, descsz, _typ = struct.unpack_from("<III", note, pos)
        name = note[pos + 12:pos + 12 + namesz].rstrip(b"\0")
        desc_off = pos + 12 + ((namesz + 3) & ~3)
        if name == b"Cerebras" and descsz >= 8:
            return struct.unpack_from("<II", note, desc_off)
        pos = desc_off + ((descsz + 3) & ~3)
    return None


def decode_rectangle(paddr: int, fabric: tuple[int, int] | None) -> tuple[int, int, int, int] | None:
    """(x, y, width, height) of a segment's PE rectangle, or None if implausible."""
    if fabric is None:
        return None
    fw, fh = fabric
    origin, w, h = paddr >> 40, (paddr >> 20) & 0xFFFFF, paddr & 0xFFFFF
    x, y = origin % fw, origin // fw
    if w < 1 or h < 1 or x + w > fw or y + h > fh:
        return None
    return x, y, w, h


def memory_summary(elf: Elf) -> dict:
    """Allocated bytes by class, the address extent of PE RAM use and its gaps."""
    by_class: dict[str, int] = {}
    ram = []
    config = []
    for s in elf.sections:
        if not s.allocated or s.size == 0:
            continue
        if s.cls == "config":
            config.append({"section": s.name, "addr": s.addr, "bytes": s.size})
            continue
        by_class[s.cls] = by_class.get(s.cls, 0) + s.size
        ram.append((s.addr, s.addr + s.size))
    ram.sort()
    gaps = 0
    covered_end = None
    for start, end in ram:
        if covered_end is not None and start > covered_end:
            gaps += start - covered_end
        covered_end = end if covered_end is None else max(covered_end, end)
    used = sum(by_class.values())
    return {
        "bytes": dict(sorted(by_class.items())),
        "allocated_bytes": used,
        "lowest_address": ram[0][0] if ram else None,
        "end_address": covered_end,
        "gap_bytes": gaps,
        "config_bytes": sum(c["bytes"] for c in config),
        "config_sections": len(config),
    }


def user_symbols(elf: Elf, limit: int = 12) -> dict:
    """Largest non-runtime data objects and functions (tasks) by size."""
    objects = sorted((s for s in elf.symbols if s.type == STT_OBJECT and not s.runtime and s.size),
                     key=lambda s: (-s.size, s.source_name))
    funcs = sorted((s for s in elf.symbols if s.type == STT_FUNC and not s.runtime and s.size),
                   key=lambda s: (-s.size, s.name))
    return {
        "objects": [{"name": s.source_name, "section": s.section, "bytes": s.size,
                     **({"dsd_base": True} if s.name != s.source_name else {})}
                    for s in objects[:limit]],
        "functions": [{"name": s.name, "bytes": s.size} for s in funcs[:limit]],
        "omitted": max(0, len(objects) - limit) + max(0, len(funcs) - limit),
    }


class PcMap:
    """Word-addressed PC -> sized FUNC symbol (trace PCs are 16-bit word addresses)."""

    def __init__(self, elf: Elf):
        self._funcs = [(s.value // 2, (s.value + s.size) // 2, s.name) for s in elf.functions()]

    def __call__(self, pc_word: int) -> str | None:
        lo, hi = 0, len(self._funcs)
        while lo < hi:
            mid = (lo + hi) // 2
            if self._funcs[mid][0] <= pc_word:
                lo = mid + 1
            else:
                hi = mid
        if lo and self._funcs[lo - 1][0] <= pc_word < self._funcs[lo - 1][1]:
            return self._funcs[lo - 1][2]
        return None
