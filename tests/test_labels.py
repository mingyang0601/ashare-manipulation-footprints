"""The released label file is well-formed and contains no free-text fields."""
import pandas as pd

from paths import LABELS


def test_label_schema():
    lab = pd.read_csv(LABELS, dtype=str)
    assert list(lab.columns) == ["doc_id", "published", "issuer", "code", "name_in_doc", "phase", "start", "end",
                                 "methods", "match", "window_source", "neeq", "url"]
    assert len(lab) == 1170
    assert lab["code"].str.fullmatch(r"\d{6}").all()
    assert set(lab["phase"]) <= {"建仓", "拉抬", "出货", "维持股价", "打压", "整体"}
    s, e, pub = (pd.to_datetime(lab[c]) for c in ("start", "end", "published"))
    assert (s <= e).all()
    assert (e <= pub).all()                                  # a label is only usable after its decision is published
