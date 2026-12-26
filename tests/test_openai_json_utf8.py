"""Verify oai_sb_append_json_str in src/qwen4_openai.h sanitizes truncated/invalid UTF-8."""

import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest


REPO_ROOT = Path(__file__).resolve().parents[1]
OPENAI_H = REPO_ROOT / "src" / "qwen4_openai.h"


def extract_json_str_snippet() -> str:
    text = OPENAI_H.read_text(encoding="utf-8")
    m = re.search(
        r"(typedef struct \{.*?\} oai_sb_t;.*?^static void oai_sb_append_json_str\(.*?^\})",
        text,
        re.MULTILINE | re.DOTALL,
    )
    if not m:
        raise AssertionError("Could not locate oai_sb_append_json_str in src/qwen4_openai.h")
    return m.group(1)


HARNESS_TEMPLATE = r"""
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

__SNIPPET__

int main(void) {
    uint8_t buf[4096];
    size_t n = fread(buf, 1, sizeof(buf), stdin);
    oai_sb_t sb;
    oai_sb_init(&sb, 16);
    oai_sb_append_json_str(&sb, buf, n);
    fwrite(sb.buf, 1, sb.len, stdout);
    oai_sb_free(&sb);
    return 0;
}
"""


@unittest.skipUnless(shutil.which("cc"), "C compiler required")
class OpenAIJsonUtf8Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmpdir = tempfile.TemporaryDirectory()
        src = Path(cls._tmpdir.name) / "harness.c"
        cls.bin = Path(cls._tmpdir.name) / "harness"
        src.write_text(
            HARNESS_TEMPLATE.replace("__SNIPPET__", extract_json_str_snippet()),
            encoding="utf-8",
        )
        subprocess.run(
            ["cc", "-Wall", "-Wextra", "-Wno-unused-function", "-Werror", "-O2", str(src), "-o", str(cls.bin)],
            check=True,
        )

    @classmethod
    def tearDownClass(cls):
        cls._tmpdir.cleanup()

    def encode_json_str(self, raw: bytes) -> str:
        proc = subprocess.run([str(self.bin)], input=raw, capture_output=True, check=True)
        # Must strictly decode as valid UTF-8 and parse as a JSON string.
        decoded = proc.stdout.decode("utf-8")
        return json.loads(decoded)

    def test_ascii_escapes_and_control_chars(self):
        raw = b'a"\\\n\r\t\x01z'
        self.assertEqual(self.encode_json_str(raw), 'a"\\\n\r\t\x01z')

    def test_valid_multibyte_utf8(self):
        text = "ü中文🚀"
        self.assertEqual(self.encode_json_str(text.encode("utf-8")), text)

    def test_truncated_cjk_tail_is_sanitized(self):
        # "中文" truncated to 5 bytes (complete "中" + 2/3 bytes of "文"), as happens at max_tokens.
        raw = "中文".encode("utf-8")[:5]
        self.assertEqual(self.encode_json_str(raw), "中\ufffd\ufffd")

    def test_truncated_emoji_tail_is_sanitized(self):
        raw = b"ok" + "🚀".encode("utf-8")[:3]
        self.assertEqual(self.encode_json_str(raw), "ok\ufffd\ufffd\ufffd")

    def test_stray_continuation_and_invalid_rfc3629_sequences(self):
        self.assertEqual(self.encode_json_str(b"\x80A"), "\ufffdA")
        self.assertEqual(self.encode_json_str(b"\xc0\xaf"), "\ufffd\ufffd")
        self.assertEqual(self.encode_json_str(b"\xe0\x80\xaf"), "\ufffd\ufffd\ufffd")
        self.assertEqual(self.encode_json_str(b"\xed\xa0\x80"), "\ufffd\ufffd\ufffd")
        self.assertEqual(self.encode_json_str(b"\xf4\x90\x80\x80"), "\ufffd\ufffd\ufffd\ufffd")


if __name__ == "__main__":
    unittest.main()
