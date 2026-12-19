# test_stage9c.py
# WHY: unit tests for Stage 9c loaders (source_url requirement, placeholder
# rejection) and the cheaper-further-out saving rule.

from pathlib import Path
import pandas as pd
import numpy as np

import config
from stage9c_utils import (
    estimate_saving_rule,
    load_dorms,
    load_transport,
    load_universities,
    wait_time_warning,
)


def test_loader_rejects_missing_source(tmp_path: Path):
    p = tmp_path / "dorms_test.csv"
    df = pd.DataFrame([
        {
            "university": "Uni X", "dorm_name": "D1", "room_type": "single_room_shared_flat",
            "rent_eur_min": "250", "rent_eur_max": "350", "furnished": "yes",
            "includes_utilities": "yes", "includes_internet": "yes", "bike_storage": "yes",
            "parking": "no", "wait_time_months": "6", "application_opens": "May",
            "apply_url": "https://example.org/apply", "source_url": "https://example.org/page",
            "date_accessed": "2026-01-01",
        },
        {
            "university": "EXAMPLE_REPLACE_ME", "dorm_name": "D0", "room_type": "unknown",
            "rent_eur_min": "", "rent_eur_max": "", "furnished": "unknown",
            "includes_utilities": "unknown", "includes_internet": "unknown", "bike_storage": "unknown",
            "parking": "unknown", "wait_time_months": "unknown", "application_opens": "",
            "apply_url": "", "source_url": "", "date_accessed": "",
        },
        {
            "university": "Uni X", "dorm_name": "D2", "room_type": "studio_private",
            "rent_eur_min": "400", "rent_eur_max": "500", "furnished": "no",
            "includes_utilities": "yes", "includes_internet": "unknown", "bike_storage": "unknown",
            "parking": "unknown", "wait_time_months": "unknown", "application_opens": "",
            "apply_url": "", "source_url": "", "date_accessed": "",
        },
    ])
    df.to_csv(p, index=False)
    loaded = load_dorms(p)
    assert len(loaded) == 1
    assert loaded.iloc[0]["dorm_name"] == "D1"
    print("[test] loader rejects placeholder and missing source_url passed")


def test_saving_rule():
    # heavy overlap -> unclear
    res = estimate_saving_rule(400, 500, 650, 380, 480, 620, 60, 60)
    assert res["status"] == "unclear", res
    # low overlap + cheaper outer -> estimated saving
    res2 = estimate_saving_rule(600, 750, 900, 300, 380, 450, 60, 60)
    assert res2["status"] == "estimated_saving", res2
    # low overlap but outer more expensive -> unclear
    res3 = estimate_saving_rule(300, 380, 450, 600, 750, 900, 60, 60)
    assert res3["status"] == "unclear", res3
    print("[test] saving rule passed")


def test_wait_time_warning():
    assert wait_time_warning("6") is True
    assert wait_time_warning("unknown") is True
    assert wait_time_warning("3") is False
    print("[test] wait_time_warning passed")


if __name__ == "__main__":
    test_saving_rule()
    test_wait_time_warning()
    with __import__("tempfile").TemporaryDirectory() as td:
        test_loader_rejects_missing_source(Path(td))
    print("[test] all Stage 9c unit tests passed")