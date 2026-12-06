import llm_extract as L


def test_parse_takes_first_json_object_and_forces_doc_id():
    d = L.parse('Result: {"doc_id": "x", "names_stocks": true, "stocks": [{"name": "A", "phases": []}]} done', "123")
    assert d["doc_id"] == "123"
    assert d["names_stocks"] is True
    assert d["case_start"] is None


def test_prompt_forbids_personal_names():
    assert "Never output a person's name" in L.system_prompt()
