"""Regression guards for CodeQL findings: XSS, error leakage, path handling, SRI."""
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEB = (ROOT / "LMAgent" / "agent_web.py").read_text()
CORE = (ROOT / "LMAgent" / "agent_core.py").read_text()
UI = (ROOT / "LMAgent" / "agent_web_ui.html").read_text()


class ErrorLeakageTests(unittest.TestCase):
    def test_no_exception_text_in_responses(self):
        bad = re.findall(r'jsonify\(\{"error":\s*(?:str\(\w+\)|f"[^"]*\{\w+\}[^"]*")', WEB)
        self.assertEqual(bad, [])
        self.assertNotIn('Response(f"Error: {exc}"', WEB)

    def test_command_output_has_no_exception_text(self):
        self.assertNotIn('f"Could not load todos: {e}"', WEB)


class PathHandlingTests(unittest.TestCase):
    def test_web_paths_use_confinement_helper(self):
        self.assertIn("resolve_within", WEB)
        self.assertNotIn("Safety.validate_path(WORKSPACE, path)", WEB)

    def test_upload_uses_sanitized_stem_for_collisions(self):
        self.assertNotIn('f"{Path(name).stem}_{counter}{ext}"', WEB)

    def test_session_files_use_checked_ids(self):
        self.assertNotRegex(CORE, r'/ f"\{session_id\}[^"]*\.json"')
        self.assertNotRegex(CORE, r'/ f"\{sid\}[^"]*\.json"')

    def test_agent_tool_path_validation_normalises_before_use(self):
        m = re.search(r"def validate_path\(.*?\n    @staticmethod", CORE, re.S)
        self.assertIsNotNone(m)
        self.assertIn("os.path.realpath", m.group(0))


class XssTests(unittest.TestCase):
    def test_served_html_is_sandboxed(self):
        self.assertIn("Content-Security-Policy", WEB)
        self.assertRegex(WEB, r"sandbox")
        self.assertIn("nosniff", WEB)

    def test_messages_are_sanitized_before_innerhtml(self):
        self.assertIn("DOMPurify.sanitize(", UI)
        self.assertNotRegex(UI, r"asHtml\)\s*body\.innerHTML\s*=\s*html\b")


class SriTests(unittest.TestCase):
    def test_external_scripts_have_integrity(self):
        tags = re.findall(r"<script\b[^>]*\bsrc=[\"']https?://[^>]*>", UI)
        self.assertGreaterEqual(len(tags), 2)
        for t in tags:
            self.assertRegex(t, r'integrity="sha384-[A-Za-z0-9+/=]+"')
            self.assertIn('crossorigin="anonymous"', t)


if __name__ == "__main__":
    unittest.main()
