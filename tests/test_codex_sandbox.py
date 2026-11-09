"""Standard-library tests for Phase 0 snapshot and network policy."""
import importlib.util
import json
from pathlib import Path
import socket
import tarfile
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


snapshot = load("codex_snapshot", ROOT / "scripts/codex_snapshot.py")
proxy = load("egress_proxy", ROOT / "docker/codex/egress_proxy.py")
seed = load("seed_workspace", ROOT / "docker/codex/seed_workspace.py")


class SnapshotTests(unittest.TestCase):
    def test_current_mobile_files_included_but_secrets_environments_and_history_excluded(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "source"
            for name, value in {
                "README.md": "current source", "mobile/App.tsx": "changed mobile source",
                "mobile/.git/config": "historical credentials", "backend/server.local.json": '{"token":"' + "live-secret-" * 4 + '"}',
                ".venv/a.py": "skip", "mobile/node_modules/a.js": "skip",
                "mobile/android/app/debug.keystore": "skip", ".env": "skip",
                "backend/runtime/secret.log": "skip", "weights/a.pt": "model bytes",
            }.items():
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(value)
            archive = Path(temp) / "snapshot.tar"
            result = snapshot.create_snapshot(root, archive)
            names = {item["path"] for item in result["files"]}
            self.assertEqual(names, {"README.md", "mobile/App.tsx", "weights/a.pt"})
            with tarfile.open(archive) as stream:
                self.assertIn(".sandbox/READY", stream.getnames())
                self.assertIn(".sandbox/snapshot-manifest.json", stream.getnames())
                self.assertTrue(all(member.isfile() for member in stream.getmembers()))

    def test_live_token_copied_to_innocent_file_is_blocked(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "source"
            (root / "backend").mkdir(parents=True)
            secret = "local-credential-for-test-1234567890"
            (root / "backend/server.local.json").write_text(json.dumps({"token": secret}))
            (root / "innocent.bin").write_bytes(b"prefix" + secret.encode() + b"suffix")
            archive = Path(temp) / "snapshot.tar"
            with self.assertRaisesRegex(ValueError, "innocent.bin"):
                snapshot.create_snapshot(root, archive)
            self.assertFalse(archive.exists())

    def test_private_key_is_blocked_without_printing_value(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "source"
            root.mkdir()
            marker = b"-----BEGIN " + b"PRIVATE KEY-----\nsensitive"
            (root / "bad.txt").write_bytes(marker)
            with self.assertRaisesRegex(ValueError, "bad.txt") as error:
                snapshot.create_snapshot(root, Path(temp) / "out.tar")
            self.assertNotIn("sensitive", str(error.exception))

    def test_output_inside_source_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaisesRegex(ValueError, "outside"):
                snapshot.create_snapshot(Path(temp), Path(temp) / "out.tar")

    def test_symlink_not_followed(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "source"
            root.mkdir()
            external = Path(temp) / "external"
            external.write_text("private outside source")
            try:
                (root / "link").symlink_to(external)
            except OSError:
                self.skipTest("Host does not permit symlink creation")
            result = snapshot.create_snapshot(root, Path(temp) / "out.tar")
            self.assertEqual(result["files"], [])


class ProxyPolicyTests(unittest.TestCase):
    def test_domain_boundaries_and_ip_literals(self):
        self.assertTrue(proxy.allowed_host("auth.openai.com"))
        self.assertTrue(proxy.allowed_host("registry.npmjs.org"))
        for host in ("evilopenai.com", "openai.com.evil.example", "127.0.0.1", "169.254.169.254", "host.docker.internal", "example.com"):
            self.assertFalse(proxy.allowed_host(host), host)

    def test_dns_rebinding_private_answer_is_rejected(self):
        result = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 443))]
        with patch.object(socket, "getaddrinfo", return_value=result):
            with self.assertRaisesRegex(ValueError, "Non-public"):
                proxy.public_addresses("openai.com", 443)


class SeedTests(unittest.TestCase):
    def test_seed_with_explicit_file_extraction(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "source"
            root.mkdir()
            (root / "README.md").write_text("baseline")
            archive = Path(temp) / "snapshot.tar"
            snapshot.create_snapshot(root, archive)
            destination = Path(temp) / "volume"
            destination.mkdir()
            with patch.object(seed.shutil, "chown"), patch.object(seed.subprocess, "run"):
                seed.seed(archive, destination)
            self.assertEqual((destination / "Animal_Vocalization/README.md").read_text(), "baseline")
            with self.assertRaisesRegex(RuntimeError, "nonempty"):
                seed.seed(archive, destination)

    def test_seed_rejects_links_and_traversal(self):
        for name, kind in [("../escape", tarfile.REGTYPE), ("link", tarfile.SYMTYPE)]:
            with self.subTest(name=name), tempfile.TemporaryDirectory() as temp:
                archive = Path(temp) / "bad.tar"
                with tarfile.open(archive, "w") as stream:
                    info = tarfile.TarInfo(name)
                    info.type = kind
                    info.linkname = "outside"
                    stream.addfile(info)
                root = Path(temp) / "volume"
                root.mkdir()
                with self.assertRaisesRegex(RuntimeError, "Unsafe"):
                    seed.seed(archive, root)


if __name__ == "__main__":
    unittest.main()