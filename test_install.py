import hashlib
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import build
import install
import package_release


class Installer(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.archive = self.root / "stock.zip"
        self.payload = self.root / "payload"
        self.payload.mkdir()
        self.exe = b"test executable"
        with zipfile.ZipFile(self.archive, "x") as archive:
            archive.writestr("flm.exe", self.exe)
            for name in (
                "LICENSE_BINARY.txt",
                "LICENSE_RUNTIME.txt",
                "THIRD_PARTY_NOTICES.txt",
                "gemm.dll",
                "lfm3_npu.dll",
                build.MM.as_posix(),
            ):
                archive.writestr(name, b"original")
        hashes = {}
        for name in install.PAYLOAD:
            path = self.payload / name
            path.write_bytes(name.encode())
            hashes[name] = build.digest(path)
        self.enterContext(patch.object(install, "PAYLOAD", hashes))
        self.enterContext(
            patch.object(install, "STOCK_HASH", build.digest(self.archive))
        )
        self.enterContext(
            patch.object(build, "EXE_HASH", hashlib.sha256(self.exe).hexdigest())
        )
        self.enterContext(patch("builtins.print"))

    def test_staged_files_and_existing_install(self):
        install.install(self.root, self.archive)
        dest = self.root / "runtime"
        self.assertEqual((dest / "flm.exe").read_bytes(), self.exe)
        for name in (
            "LICENSE_RUNTIME.txt",
            "LICENSE_BINARY.txt",
            "THIRD_PARTY_NOTICES.txt",
        ):
            self.assertEqual((dest / name).read_bytes(), b"original")
        for name, expected in install.PAYLOAD.items():
            path = dest / (build.MM if name == "mm.xclbin" else name)
            self.assertEqual(build.digest(path), expected)
        self.assertEqual(len((dest / "turbo.sha256").read_text().splitlines()), 4)
        with self.assertRaises(FileExistsError):
            install.install(self.root, self.archive)
        self.assertEqual((dest / "flm.exe").read_bytes(), self.exe)

    def test_broken_archive_never_extracted(self):
        self.archive.write_bytes(b"corrupt")
        with (
            patch("install.zipfile.ZipFile") as unzip,
            self.assertRaisesRegex(ValueError, "SHA-256"),
        ):
            install.install(self.root, self.archive)
        unzip.assert_not_called()
        self.assertFalse((self.root / "runtime").exists())

    def test_bad_payload_fails_before_download(self):
        (self.payload / "gemm.dll").write_bytes(b"corrupt")
        with (
            patch("install.urllib.request.urlopen") as download,
            self.assertRaisesRegex(ValueError, "gemm.dll"),
        ):
            install.install(self.root)
        download.assert_not_called()
        self.assertFalse((self.root / "runtime").exists())

    def test_package_rejects_other_builds(self):
        (self.root / "gemm.dll").write_bytes(b"wrong")
        with self.assertRaisesRegex(ValueError, "gemm.dll"):
            package_release.package(self.root, self.root / "release.zip")
        self.assertFalse((self.root / "release.zip").exists())

    def test_quick_start_matches_both_guides(self):
        def commands(name):
            return (
                (build.ROOT / name)
                .read_text(encoding="utf8")
                .split("```powershell")[1]
                .split("```")[0]
            )

        for name in ("README.md", "README.ja.md"):
            self.assertEqual(commands(name), commands("START.md"))
