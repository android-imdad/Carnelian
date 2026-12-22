"""The RUNPATH rule of engine packages (tools/packaging/elf_check.py, called by package_engine.py for a Linux package): every ELF looks for its libraries beside itself ($ORIGIN),
never in a folder of the build machine.  The ELF files here are tiny hand-made images."""

import struct
import sys
import tempfile
import unittest
from pathlib import Path

from strata_control import components

ROOT = Path(__file__).resolve().parents[2]
PACK = ROOT.parent / "tools" / "packaging"
sys.path.insert(0, str(PACK))
import elf_check  # noqa: E402
import package_engine  # noqa: E402


def elf_with(entries: list[str], tag: int = 29, big: bool = False) -> bytes:
    """A minimal 64-bit ELF: header, a .dynstr, a .dynamic holding one DT_RUNPATH (or DT_RPATH) with the entries joined by ':', and three section headers (null, .dynamic, .dynstr)."""
    e = ">" if big else "<"
    dynstr = b"\0" + ":".join(entries).encode() + b"\0"
    dyn = struct.pack(e + "qQ", tag, 1) + struct.pack(e + "qQ", 0, 0)
    off_dynstr = 64
    off_dyn = off_dynstr + len(dynstr)
    off_dyn += (-off_dyn) % 8
    shoff = off_dyn + len(dyn)
    header = b"\x7fELF" + bytes([2, 2 if big else 1, 1, 0]) + bytes(8) + struct.pack(e + "HHIQQQIHHHHHH", 3, 0xB7, 1, 0, 0, shoff, 0, 64, 0, 0, 64, 3, 0)
    sh_null = bytes(64)
    sh_dynamic = struct.pack(e + "IIQQQQIIQQ", 0, 6, 0, 0, off_dyn, len(dyn), 2, 0, 8, 16)
    sh_dynstr = struct.pack(e + "IIQQQQIIQQ", 0, 3, 0, 0, off_dynstr, len(dynstr), 0, 0, 1, 0)
    return header + dynstr + bytes(off_dyn - off_dynstr - len(dynstr)) + dyn + sh_null + sh_dynamic + sh_dynstr


class Elf(unittest.TestCase):
    def test_the_entries_are_read_and_only_origin_ones_pass(self):
        self.assertEqual(elf_check.runpath_entries(elf_with(["$ORIGIN", "/opt/rocm/lib"])), ["$ORIGIN", "/opt/rocm/lib"])
        self.assertEqual(elf_check.bad_entries(elf_with(["$ORIGIN", "/opt/rocm/lib"])), ["/opt/rocm/lib"])
        self.assertEqual(elf_check.bad_entries(elf_with(["$ORIGIN/../lib", "${ORIGIN}/x"])), [])
        self.assertEqual(elf_check.bad_entries(elf_with(["/usr/local/cuda-13.0/targets/sbsa-linux/lib"], tag=15)), ["/usr/local/cuda-13.0/targets/sbsa-linux/lib"])      # DT_RPATH too
        self.assertEqual(elf_check.bad_entries(elf_with(["/x"], big=True)), ["/x"])                                                                                      # big endian
        self.assertEqual(elf_check.runpath_entries(b"not an elf" * 20), [])
        self.assertEqual(elf_check.runpath_entries(b"\x7fELF" + bytes(10)), [])                                                                                          # truncated: no entries, no crash

    def test_soname_is_read_from_section_and_program_headers(self):
        self.assertEqual(elf_check.soname(elf_with(["libamd_comgr.so.3"], tag=14)), "libamd_comgr.so.3")
        self.assertEqual(elf_check.soname(elf_with(["libamd_comgr.so.3"], tag=14, big=True)), "libamd_comgr.so.3")
        self.assertIsNone(elf_check.soname(elf_with(["$ORIGIN"])))
        self.assertIsNone(elf_check.soname(b"not an elf" * 20))
        # stripped section headers (shnum=0): fallback to PT_DYNAMIC + PT_LOAD
        dynstr = b"\0libamd_comgr.so.3\0"
        phoff, phentsize, phnum = 64, 56, 2
        off_dynstr = phoff + phentsize * phnum
        off_dyn = (off_dynstr + len(dynstr) + 7) // 8 * 8
        dyn = struct.pack("<qQ", 5, 0x1000 + off_dynstr) + struct.pack("<qQ", 14, 1) + struct.pack("<qQ", 0, 0)
        total = off_dyn + len(dyn)
        header = (b"\x7fELF" + bytes([2, 1, 1, 0]) + bytes(8) +
                  struct.pack("<HHIQQQIHHHHHH", 3, 0x3E, 1, 0, phoff, 0, 0, 64, phentsize, phnum, 0, 0, 0))
        ph_load = struct.pack("<IIQQQQQQ", 1, 5, 0, 0x1000, 0x1000, total, total, 0x1000)
        ph_dyn = struct.pack("<IIQQQQQQ", 2, 6, off_dyn, 0x1000 + off_dyn, 0x1000 + off_dyn, len(dyn), len(dyn), 8)
        raw = header + ph_load + ph_dyn + dynstr + bytes(off_dyn - off_dynstr - len(dynstr)) + dyn
        self.assertEqual(elf_check.soname(raw), "libamd_comgr.so.3")
        # malformed sh_link=0 and out-of-bounds DT_SONAME offset must return None instead of reading adjacent bytes
        bad_shlink = bytearray(elf_with(["libamd_comgr.so.3"], tag=14))
        shoff, = struct.unpack_from("<Q", bad_shlink, 0x28)
        struct.pack_into("<I", bad_shlink, shoff + 64 + 40, 0)                      # .dynamic sh_link = 0 (SHT_NULL)
        self.assertIsNone(elf_check.soname(bytes(bad_shlink)))
        bad_off = bytearray(elf_with(["libamd_comgr.so.3"], tag=14))
        dyn_off, = struct.unpack_from("<Q", bad_off, shoff + 64 + 24)
        struct.pack_into("<Q", bad_off, dyn_off + 8, 999)                           # DT_SONAME past .dynstr sh_size
        self.assertIsNone(elf_check.soname(bytes(bad_off)))
        # ./ prefixed paths in explicit files list normalize cleanly
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            lib = elf_with(["libamd_comgr.so.3"], tag=14)
            (p / "libamd_comgr.so").write_bytes(lib)
            (p / "libamd_comgr.so.3").write_bytes(lib)
            self.assertEqual(elf_check.soname_problems(p, ["./libamd_comgr.so", "./libamd_comgr.so.3"]), [])


class Packaging(unittest.TestCase):
    def package(self, td, target, programs):
        src = Path(td) / "src"
        src.mkdir()
        exe = "strata.exe" if target.startswith("windows") else "strata"
        (src / exe).write_bytes(programs.get(exe, b"engine-" * 40))
        for name, data in programs.items():
            (src / name).write_bytes(data)
        out = Path(td) / "out"
        out.mkdir()
        return package_engine.build(src, "cuda", "9.9.9", target, out, archs=("sm_86",), variant="cuda13")

    def test_a_linux_package_whose_program_looks_in_the_build_machines_toolkit_is_refused(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            with self.assertRaises(SystemExit) as caught:
                self.package(td, "linux-x86_64", {"strata": elf_with(["/usr/local/cuda-13.0/lib64"])})
            self.assertIn("/usr/local/cuda-13.0/lib64", str(caught.exception))
            self.assertIn("CMAKE_INSTALL_RPATH", str(caught.exception))
            self.assertFalse((Path(td) / "out" / "9.9.9-linux-x86_64-cuda-cuda13").exists())

    def test_a_bundled_library_with_a_build_machine_path_is_refused_too(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            with self.assertRaises(SystemExit) as caught:
                self.package(td, "linux-x86_64", {"strata": elf_with(["$ORIGIN"]), "libcudart.so.13": elf_with(["/opt/conda/lib"])})
            self.assertIn("libcudart.so.13", str(caught.exception))

    def test_origin_only_and_no_runpath_pass_and_other_platforms_are_not_looked_at(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            folder = self.package(td, "linux-x86_64", {"strata": elf_with(["$ORIGIN"]), "libcudart.so.13": elf_with([])})
            self.assertTrue((folder / "engine-component.json").is_file())
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            folder = self.package(td, "windows-x86_64", {"strata.exe": elf_with(["/usr/lib"])})          # a Windows package has no RUNPATH rule
            self.assertTrue((folder / "engine-component.json").is_file())

    def test_unmapped_dynstr_is_refused_while_mapped_dynstr_passes(self):
        def elf_with_phdr(load_vaddr: int, load_filesz: int, strtab_vaddr: int, strsz: int = 16) -> bytes:
            dyn = (struct.pack("<qQ", 5, strtab_vaddr) + struct.pack("<qQ", 10, strsz) +
                   struct.pack("<qQ", 29, 1) + struct.pack("<qQ", 0, 0))
            dynstr = b"\0$ORIGIN\0" + b"\0" * 8
            phoff = 64
            phentsize, phnum = 56, 2
            off_dynstr = phoff + phentsize * phnum
            off_dyn = off_dynstr + len(dynstr)
            off_dyn += (-off_dyn) % 8
            shoff = off_dyn + len(dyn)
            header = (b"\x7fELF" + bytes([2, 1, 1, 0]) + bytes(8) +
                      struct.pack("<HHIQQQIHHHHHH", 3, 0x3E, 1, 0, phoff, shoff, 0, 64, phentsize, phnum, 64, 3, 0))
            ph_load = struct.pack("<IIQQQQQQ", 1, 5, 0, load_vaddr, load_vaddr, load_filesz, load_filesz, 0x1000)
            ph_dyn = struct.pack("<IIQQQQQQ", 2, 6, off_dyn, 0x2000, 0x2000, len(dyn), len(dyn), 8)
            sh_null = bytes(64)
            sh_dynamic = struct.pack("<IIQQQQIIQQ", 0, 6, 0, 0x2000, off_dyn, len(dyn), 2, 0, 8, 16)
            sh_dynstr = struct.pack("<IIQQQQIIQQ", 0, 3, 0, strtab_vaddr, off_dynstr, len(dynstr), 0, 0, 1, 0)
            return header + ph_load + ph_dyn + dynstr + bytes(off_dyn - off_dynstr - len(dynstr)) + dyn + sh_null + sh_dynamic + sh_dynstr

        self.assertTrue(elf_check.dynstr_mapped(elf_with_phdr(0x1000, 0x400, 0x1100, 16)))
        self.assertFalse(elf_check.dynstr_mapped(elf_with_phdr(0x1000, 0x100, 0x5000, 16)))
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            with self.assertRaises(SystemExit) as caught:
                self.package(td, "linux-x86_64", {"strata": elf_with_phdr(0x1000, 0x100, 0x5000, 16)})
            self.assertIn(".dynstr", str(caught.exception))

    def test_a_linux_library_bundled_without_its_dt_soname_is_refused(self):
        lib = elf_with(["libamd_comgr.so.3"], tag=14)
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            with self.assertRaises(SystemExit) as caught:
                self.package(td, "linux-x86_64", {"strata": elf_with(["$ORIGIN"]), "libamd_comgr.so": lib})
            self.assertIn("libamd_comgr.so.3", str(caught.exception))
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            folder = self.package(td, "linux-x86_64", {"strata": elf_with(["$ORIGIN"]), "libamd_comgr.so.3": lib})
            self.assertTrue((folder / "libamd_comgr.so.3").is_file())


if __name__ == "__main__":
    unittest.main()
