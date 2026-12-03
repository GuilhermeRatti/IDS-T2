from obesity.data import codebook, spec

_DOC = """
<html><body><div class="pagebreak">
 <h3 class="vartitle" id="DBQ700">DBQ700 - How healthy is the diet</h3>
 <dl><dt>Variable Name: </dt><dd>DBQ700</dd><dt>SAS Label: </dt><dd>How healthy is the diet</dd>
     <dt>English Text: </dt><dd>In general,   how healthy?</dd><dt>Target: </dt><dd> Both 16 YEARS -
     150 YEARS</dd></dl>
 <table class="values"><thead><tr><th>Code</th><th>Desc</th><th>Count</th></tr></thead><tbody>
  <tr><td>1</td><td>Excellent</td><td>471</td></tr>
  <tr><td>7</td><td>Refused</td><td>0</td></tr>
  <tr><td>9</td><td>Don't know</td><td>2</td></tr>
  <tr><td>.</td><td>Missing</td><td>3093</td></tr></tbody></table>
</div></body></html>"""


def test_parse_doc_extracts_fields_and_codes():
    entry = codebook.parse_doc(_DOC)["DBQ700"]
    assert entry["label"] == "How healthy is the diet"
    assert entry["question"] == "In general, how healthy?"  # espaços colapsados
    assert entry["target"] == "Both 16 YEARS - 150 YEARS"
    assert [v["code"] for v in entry["values"]] == ["1", "7", "9", "."]
    assert codebook.value_labels(entry) == {1.0: "Excellent", 7.0: "Refused", 9.0: "Don't know"}


def _var(codes):
    return spec.Variable("DBQ700", "DBQ", "habitos_alimentares", spec.KIND_ORDINAL, missing_codes=codes)


def test_audit_accepts_correct_codes():
    book = {"DBQ700": codebook.parse_doc(_DOC)["DBQ700"]}
    assert codebook.audit_missing_codes(book, [_var((7, 9))]) == []


def test_audit_catches_wrong_and_missing_codes():
    book = {"DBQ700": codebook.parse_doc(_DOC)["DBQ700"]}
    problems = codebook.audit_missing_codes(book, [_var((77, 99))])
    assert any("77" in p and "não existe" in p for p in problems)  # código inventado
    assert any("7" in p and "Refused" in p for p in problems)  # Refused não tratado
    assert codebook.audit_missing_codes(book, [_var((7,))]) != []  # falta o "Don't know"
