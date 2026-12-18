import pytest
from pathlib import Path
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(not (ROOT / "results" / "dashboard" / "engines_last.parquet").exists(),
                                reason="run make reproduce first")
PAGES = ["app.py"] + [f"pages/{p.name}" for p in sorted((ROOT / "dashboard" / "pages").glob("*.py"))]


@pytest.mark.parametrize("page", PAGES)
def test_page_loads_without_exception(page):
    at = AppTest.from_file(str(ROOT / "dashboard" / page), default_timeout=60)
    at.run()
    assert not at.exception, [e.value for e in at.exception]


def test_empty_site_selection_shows_message():
    at = AppTest.from_file(str(ROOT / "dashboard" / "pages" / "1_Fleet_Overview.py"), default_timeout=60)
    at.run()
    at.sidebar.multiselect[0].set_value([]).run()
    assert not at.exception and any("No engines" in w.value for w in at.warning)
