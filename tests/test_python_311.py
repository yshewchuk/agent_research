"""The oldest Python the project says it runs on is 3.11. There, what stands inside the braces of an f-string may not hold
the quote around it, a backslash, a comment, or a line break unless the quotes are triple. Later versions take all of that, so
a file could break the whole package there without anyone noticing."""
import token
import tokenize
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]


def too_new(file: Path) -> list[int]:
    """The lines with an f-string that 3.11 cannot read."""
    found, around = [], []
    with tokenize.open(file) as f:
        for t in tokenize.generate_tokens(f.readline):
            inside = around and t.type not in (token.FSTRING_MIDDLE, token.FSTRING_END)
            if inside and ("\\" in t.string or t.type == token.COMMENT or any(quote in t.string for quote in around)
                           or t.type == token.NL and any(len(quote) == 1 for quote in around)):
                found.append(t.start[0])
            if t.type == token.FSTRING_START:
                around.append(t.string.lstrip("rRfFbB"))
            elif t.type == token.FSTRING_END:
                around.pop()
    return found


@pytest.mark.skipif(not hasattr(token, "FSTRING_START"), reason="this Python refuses such a file itself")
def test_every_f_string_can_be_read_by_python_3_11(tmp_path):
    bad = tmp_path / "bad.py"
    bad.write_text('''a = f"{', '.join(f"{c}" for c in "ab")}"\nb = f"{', '.join(f'{c}' for c in 'ab')}"\nc = f"""{"x"}"""\n''')
    assert set(too_new(bad)) == {1}
    files = [f for part in ("engine", "tests") for f in (ROOT / part).rglob("*.py")]
    assert len(files) > 100 and {str(f.relative_to(ROOT)): lines for f in files if (lines := too_new(f))} == {}
