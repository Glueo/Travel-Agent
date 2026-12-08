"""Skip the tests that need the ChinaTravel data when it has not been downloaded.

The data is not in this repository (see README「数据」). Tests marked `integration`
read `../data` next to the repository; without it they are skipped, not failed.
"""

from pathlib import Path

import pytest

DATA = Path(__file__).resolve().parents[2] / "data"
REQUIRED = [DATA / "raw/easy.csv", DATA / "raw/human.csv",
            DATA / "upstream/ChinaTravel/ChinaTravel-main", DATA / "sandbox/database"]


def pytest_collection_modifyitems(config, items):
    missing = [str(path.relative_to(DATA.parent)) for path in REQUIRED if not path.exists()]
    if not missing:
        return
    skip = pytest.mark.skip(reason="ChinaTravel 数据未下载：缺 " + ", ".join(missing))
    for item in items:
        if "integration" in item.keywords:
            item.add_marker(skip)
