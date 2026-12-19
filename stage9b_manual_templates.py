# stage9b_manual_templates.py
# WHY: create/ensure manual CSV templates for WG, dorm and transport tables.
# Never overwrite user-filled files.

from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

import config


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def ensure_wg_template() -> None:
    path = config.WG_MANUAL_CSV
    if path.exists():
        print(f"[manual] exists, not overwriting: {path}")
        return
    df = pd.DataFrame([{
        "city": "EXAMPLE_REPLACE_ME",
        "semester": "WS2026/27",
        "avg_room_rent_eur": "",
        "includes_utilities": "",
        "source_name": "",
        "source_url": "",
        "date_accessed": _now_iso(),
    }])
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    print(f"[manual] created: {path}")


def ensure_dorm_template() -> None:
    path = config.DORM_MANUAL_CSV
    if path.exists():
        print(f"[manual] exists, not overwriting: {path}")
        return
    columns = [
        "city", "studierendenwerk", "rent_min_eur", "rent_max_eur",
        "includes_utilities", "includes_internet", "wait_time_months",
        "application_opens", "apply_url", "source_url", "date_accessed",
    ]
    df = pd.DataFrame([{
        "city": "EXAMPLE_REPLACE_ME",
        "studierendenwerk": "EXAMPLE",
        "rent_min_eur": "",
        "rent_max_eur": "",
        "includes_utilities": "unknown",
        "includes_internet": "unknown",
        "wait_time_months": "unknown",
        "application_opens": "",
        "apply_url": "",
        "source_url": "",
        "date_accessed": _now_iso(),
    }])
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    print(f"[manual] created: {path}")


def ensure_transport_template() -> None:
    path = config.TRANSPORT_MANUAL_CSV
    if path.exists():
        print(f"[manual] exists, not overwriting: {path}")
        return
    df = pd.DataFrame([{
        "city": "EXAMPLE_REPLACE_ME",
        "semester": "WS2026/27",
        "semester_ticket_eur": "",
        "source_name": "",
        "source_url": "",
        "date_accessed": _now_iso(),
    }])
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    print(f"[manual] created: {path}")


if __name__ == "__main__":
    ensure_wg_template()
    ensure_dorm_template()
    ensure_transport_template()