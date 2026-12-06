"""Early-warning counts on a toy panel: flags, chance expectation, lead time and the observed/expected ratio."""
import pandas as pd

import early_warning as EW


def toy():
    rows = []
    for m in ("2016-01", "2016-02", "2016-03"):
        for i in range(10):
            code = f"{i:06d}"
            score = 1.0 if (code == "000000" and m == "2016-02") else i / 100  # 000000 tops February only
            rows.append({"code": code, "month": m, "y": 0, "score": score})
    s = pd.DataFrame(rows)
    lab = pd.DataFrame([
        {"doc_id": "d1", "code": "000000", "name_in_doc": "A", "start": "2016-01-05", "end": "2016-03-20",
         "published": "2019-02-28"},
        {"doc_id": "d2", "code": "000001", "name_in_doc": "B", "start": "2016-01-05", "end": "2016-01-20",
         "published": "2018-01-31"},
    ])
    return EW.scheme_table(s, lab, lo="2016-01", hi="2016-03", k=1, col="score")


def test_flags_chance_and_lead():
    d = toy().set_index("code")
    assert d.loc["000000", "flagged"] and d.loc["000000", "first_flag"] == "2016-02"
    assert not d.loc["000001", "flagged"]
    assert abs(d.loc["000000", "p_random"] - (1 - 0.9 ** 3)) < 1e-12  # top 1 of 10 in at least one of 3 months
    assert abs(d.loc["000001", "p_random"] - 0.1) < 1e-12
    assert abs(d.loc["000000", "lead_years"] - 3.0) < 0.05


def test_summary_ratio():
    out = EW.summary(toy())
    assert out["flagged"] == 1 and out["schemes"] == 2
    assert abs(out["ratio"] - round(1 / (1 - 0.9 ** 3 + 0.1), 2)) < 1e-9
