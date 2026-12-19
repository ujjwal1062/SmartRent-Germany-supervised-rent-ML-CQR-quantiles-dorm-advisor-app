# test_stage9d_deal.py
# WHY: Unit tests for the 4 housing types and final app evaluate_listing logic.
# Verifies public dorm uses official parsed range, private dorm/studio uses ML q10-q90,
# and WG without manual data returns NO LABEL.

from app import evaluate_listing


def main():
    # 1. Public dorm: Berlin official range 173-225 EUR -> 550 EUR must be OVERPRICED
    v, e, g = evaluate_listing(
        "Public Student Dorm (Studierendenwerk / Studentenwerk)",
        550, 173, 225, 392, 634, 1031
    )
    assert "OVERPRICED" in v and "OFFICIAL DORM RANGE" in v, (v, e, g)
    print(f"[pass] 550 EUR public dorm vs 173-225 official -> {v} ({g:+.1f}%)")

    # 2. Public dorm: 200 EUR inside 173-225 -> FAIR
    v, e, g = evaluate_listing(
        "Public Student Dorm (Studierendenwerk / Studentenwerk)",
        200, 173, 225, 392, 634, 1031
    )
    assert "FAIR" in v and "OFFICIAL DORM RANGE" in v, (v, e, g)
    print(f"[pass] 200 EUR public dorm vs 173-225 official -> {v} ({g:+.1f}%)")

    # 3. Private Dorm / Private Studio: 550 EUR vs ML q10=392, q50=634, q90=1031 -> FAIR DEAL
    v, e, g = evaluate_listing(
        "Private Dorm / Commercial Student Residence (e.g. Basecamp, Youniq, furnished student studio)",
        550, 173, 225, 392, 634, 1031
    )
    assert "FAIR DEAL" in v, (v, e, g)
    print(f"[pass] 550 EUR private dorm vs ML 392-1031 -> {v} ({g:+.1f}%)")

    # 4. Private Studio: 650 EUR vs ML 392-1031 -> FAIR DEAL
    v, e, g = evaluate_listing(
        "Private Studio / Apartment (ImmoScout24 private market)",
        650, None, None, 392, 634, 1031
    )
    assert "FAIR DEAL" in v, (v, e, g)
    print(f"[pass] 650 EUR private studio vs ML 392-1031 -> {v} ({g:+.1f}%)")

    # 5. Private Studio: 1200 EUR above q90=1031 -> OVERPRICED
    v, e, g = evaluate_listing(
        "Private Studio / Apartment (ImmoScout24 private market)",
        1200, None, None, 392, 634, 1031
    )
    assert "OVERPRICED" in v, (v, e, g)
    print(f"[pass] 1200 EUR private studio vs ML 392-1031 -> {v} ({g:+.1f}%)")

    # 6. Private Studio: 300 EUR below q10=392 -> CHEAP (verify contract/scam warning)
    v, e, g = evaluate_listing(
        "Private Studio / Apartment (ImmoScout24 private market)",
        300, None, None, 392, 634, 1031
    )
    assert "CHEAP" in v and "BELOW FAIR PRIVATE RANGE" in v, (v, e, g)
    print(f"[pass] 300 EUR private studio vs ML 392-1031 -> {v} ({g:+.1f}%)")

    # 7. WG without manual table -> NO LABEL
    v, e, g = evaluate_listing(
        "WG Room (shared flat, shared bathroom/kitchen)",
        400, None, None, 392, 634, 1031, wg_median=None
    )
    assert v.startswith("NO LABEL"), (v, e, g)
    print(f"[pass] WG without manual table -> {v}")

    # 8. WG with manual median 450 -> 430 EUR is FAIR
    v, e, g = evaluate_listing(
        "WG Room (shared flat, shared bathroom/kitchen)",
        430, None, None, 392, 634, 1031, wg_median=450
    )
    assert "FAIR WG ROOM" in v, (v, e, g)
    print(f"[pass] 430 EUR WG vs manual median 450 -> {v} ({g:+.1f}%)")

    # 9. WG with manual median 450 -> 600 EUR is OVERPRICED
    v, e, g = evaluate_listing(
        "WG Room (shared flat, shared bathroom/kitchen)",
        600, None, None, 392, 634, 1031, wg_median=450
    )
    assert "OVERPRICED WG ROOM" in v, (v, e, g)
    print(f"[pass] 600 EUR WG vs manual median 450 -> {v} ({g:+.1f}%)")

    # 10. Public dorm with no official rent parsed -> NO LABEL
    v, e, g = evaluate_listing(
        "Public Student Dorm (Studierendenwerk / Studentenwerk)",
        300, None, None, 392, 634, 1031
    )
    assert v.startswith("NO LABEL"), (v, e, g)
    print(f"[pass] public dorm with missing official rent -> {v}")

    print("[test] all Stage 9d deal logic tests passed")


if __name__ == "__main__":
    main()