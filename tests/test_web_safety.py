import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "LMAgent"))

from web_safety import resolve_within, safe_session_id, session_file  # noqa: E402


class ResolveWithinTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = os.path.realpath(self._tmp.name)
        os.makedirs(os.path.join(self.root, "sub"))
        Path(self.root, "sub", "a.txt").write_text("a")
        self.outside = tempfile.TemporaryDirectory()
        Path(self.outside.name, "secret.txt").write_text("s")

    def tearDown(self):
        self._tmp.cleanup()
        self.outside.cleanup()

    def test_inside_paths_resolve(self):
        self.assertEqual(resolve_within(self.root, "sub/a.txt"), os.path.join(self.root, "sub", "a.txt"))
        self.assertEqual(resolve_within(self.root, "."), self.root)
        self.assertEqual(resolve_within(self.root, "sub/../sub/a.txt"), os.path.join(self.root, "sub", "a.txt"))

    def test_traversal_is_rejected(self):
        for p in ("../x", "sub/../../x", "../" * 10 + "etc/passwd"):
            self.assertIsNone(resolve_within(self.root, p), p)

    def test_absolute_paths_outside_are_rejected(self):
        self.assertIsNone(resolve_within(self.root, "/etc/passwd"))
        self.assertIsNone(resolve_within(self.root, os.path.join(self.outside.name, "secret.txt")))

    def test_sibling_directory_with_same_prefix_is_rejected(self):
        sibling = self.root + "_evil"
        os.makedirs(sibling, exist_ok=True)
        try:
            self.assertIsNone(resolve_within(self.root, "../" + os.path.basename(sibling)))
        finally:
            os.rmdir(sibling)

    def test_symlink_escape_is_rejected(self):
        link = os.path.join(self.root, "link")
        os.symlink(self.outside.name, link)
        self.assertIsNone(resolve_within(self.root, "link/secret.txt"))

    def test_nul_and_non_string_rejected(self):
        self.assertIsNone(resolve_within(self.root, "a\x00b"))
        self.assertIsNone(resolve_within(self.root, None))


class SessionFileTests(unittest.TestCase):
    def test_plain_ids_ok(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(session_file(d, "abc-123_X"), os.path.join(os.path.realpath(d), "abc-123_X.json"))

    def test_malicious_ids_rejected(self):
        for sid in ("../x", "a/b", "..", "", "a\x00", "x" * 200, "a.b", "..\\x"):
            with self.assertRaises(ValueError, msg=repr(sid)):
                safe_session_id(sid)
            with tempfile.TemporaryDirectory() as d:
                with self.assertRaises(ValueError, msg=repr(sid)):
                    session_file(d, sid)


if __name__ == "__main__":
    unittest.main()
