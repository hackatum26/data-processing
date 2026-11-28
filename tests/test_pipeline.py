"""Unit tests without network or databases."""

import base64
from datetime import UTC, datetime

import pytest
from botocore.exceptions import ClientError

from pipeline import catalog, config
from pipeline.llm import base
from pipeline.llm.bedrock import BedrockProvider, key_info


def fake_key(region="eu-central-1", date="20261128T092200Z", expires=43200) -> str:
    url = ("bedrock.amazonaws.com/?Action=CallWithBearerToken&X-Amz-Algorithm=AWS4-HMAC-SHA256"
           f"&X-Amz-Credential=AKIAEXAMPLE%2F20261128%2F{region}%2Fbedrock%2Faws4_request"
           f"&X-Amz-Date={date}&X-Amz-Expires={expires}&X-Amz-SignedHeaders=host&Version=1")
    return "bedrock-api-key-" + base64.b64encode(url.encode()).decode()


def client_error(code: str, message: str, status: int) -> ClientError:
    return ClientError({"Error": {"Code": code, "Message": message}, "ResponseMetadata": {"HTTPStatusCode": status}},
                       "Converse")


# ---------- key handling ----------

def test_key_info_decodes_expiry_and_region():
    info = key_info(fake_key())
    assert info.region == "eu-central-1"
    assert info.issued == datetime(2026, 11, 28, 9, 22, tzinfo=UTC)
    assert (info.expires - info.issued).total_seconds() == 43200


def test_key_info_garbage_is_none():
    assert key_info("not-a-key") is None


def test_scrub_removes_keys():
    assert "bedrock-api-key-" not in base.scrub(f"failed with {fake_key()} in header")


@pytest.mark.parametrize("err, expected", [
    (client_error("AccessDeniedException", "Authentication failed: Please make sure your API Key is valid.", 403),
     base.AuthKeyError),
    (client_error("AccessDeniedException", "Missing required parameters in the API Key", 403), base.AuthKeyError),
    (client_error("ExpiredTokenException", "The security token included in the request is expired", 403),
     base.AuthKeyError),
    (client_error("UnrecognizedClientException", "The security token is invalid", 403), base.AuthKeyError),
    (client_error("AccessDeniedException", "User: x is not authorized to perform: bedrock:InvokeModel", 403),
     base.ModelAccessError),
    (client_error("ValidationException", "bad request", 400), base.ItemError),
])
def test_classify(err, expected):
    assert isinstance(BedrockProvider().classify(err), expected)


def test_throttling_is_not_fatal():
    err = client_error("ThrottlingException", "Too many requests", 429)
    assert BedrockProvider().classify(err) is err  # botocore already retried; not mapped to a key error


def test_key_error_message():
    assert "rerun the same command" in base.KEY_EXPIRED_MSG


# ---------- input kinds ----------

def test_pair_solutions():
    files = ["exercises/exercise_02_knn_dt.pdf", "exercises/solutions/solution_02_exercise_knn_dt.pdf",
             "Old exams/Problems/exam_2018.pdf", "Old exams/Problems/repeat_exam_2018.pdf",
             "Old exams/Solutions/exam-solution-2018.pdf", "Old exams/Solutions/repeat-solution-2018.pdf",
             "Theoretical_Tutorials/02_AIinMed_Registration_turorial.pdf",
             "Theoretical_Tutorials/Solutions/02_AIM_Registration_Tutorial_2024.pdf",
             "Stanford/cs230_fall18_soln.pdf"]
    pairs = dict(catalog.pair_solutions(files))
    assert pairs["exercises/exercise_02_knn_dt.pdf"] == "exercises/solutions/solution_02_exercise_knn_dt.pdf"
    assert pairs["Old exams/Problems/exam_2018.pdf"] == "Old exams/Solutions/exam-solution-2018.pdf"
    assert pairs["Old exams/Problems/repeat_exam_2018.pdf"] == "Old exams/Solutions/repeat-solution-2018.pdf"
    assert pairs["Theoretical_Tutorials/02_AIinMed_Registration_turorial.pdf"].endswith("Tutorial_2024.pdf")
    assert pairs["Stanford/cs230_fall18_soln.pdf"] is None  # solution without problem file stays alone


def test_outline_sections_short_doc_is_one_section():
    assert [(s.start, s.end) for s in catalog.outline_sections("Sheet", 12, [])] == [(1, 12)]


def test_outline_sections_uses_outline_and_skips_front_matter():
    outline = [(0, 1, "Cover"), (0, 3, "Contents"), (0, 5, "1 Intro"), (0, 40, "2 Probability"), (1, 40, "2.1 Rules"),
               (1, 70, "2.2 Bayes"), (0, 110, "Index")]
    secs = catalog.outline_sections("Book", 120, outline)
    titles = [s.title for s in secs]
    assert titles == ["1 Intro", "2.1 Rules", "2.2 Bayes"]  # 2 Probability (70 p.) split into its subsections
    assert all(s.end - s.start + 1 <= 40 for s in secs)


def test_outline_sections_chunks_without_outline():
    secs = catalog.outline_sections("Notes", 100, [])
    assert [(s.start, s.end) for s in secs] == [(1, 40), (41, 80), (81, 100)]


def test_document_ids():
    lec = catalog.Document("ml", "2.1", "k-NN", "Lectures/2.1_kNN.pdf", [])
    ex = catalog.Document("ml", "exam-2019", "exam 2019", "Old exams/exam_2019.pdf", [], kind="exercise")
    assert (lec.id, ex.id) == ("ml/2.1", "ml/exercise/exam-2019")


# ---------- catalog ----------


def test_slide_link_format():
    assert catalog.slide_link("ML", "2.1", "ml/lecture/2.1_kNN.pdf", 10, 13) == \
        "[ML 2.1, S. 10–13](<ml/lecture/2.1_kNN.pdf#page=10>)"
    assert catalog.slide_link("DBS", "3", "dbs/lecture/dbs1_03.pdf", 4, 4) == "[DBS 3, S. 4](<dbs/lecture/dbs1_03.pdf#page=4>)"


# ---------- courses and documents from uploads ----------

def test_lecture_no_from_file_name():
    assert [catalog.lecture_no(x) for x in ("2.1_kNN", "2.Linear", "dbs1_03", "1_introduction", "intro")] == \
        ["2.1", "2", "3", "1", "intro"]
    d = catalog.lecture_document("ml", "2.1_kNN.pdf", "ml/lecture/2.1_kNN.pdf")
    assert (d.id, d.title, d.pdf_rel, d.sections) == ("ml/2.1", "kNN", "lecture/2.1_kNN.pdf", [])


def test_with_ranges_from_agent_starts():
    secs = catalog.with_ranges([(20, "C"), (3, "A"), (10, "B"), (99, "out of range")], 30)
    assert [(s.index, s.title, s.start, s.end) for s in secs] == [(1, "A", 3, 9), (2, "B", 10, 19), (3, "C", 20, 30)]


def test_documents_from_keys_only_for_existing_courses():
    cat = catalog.Catalog({"ml": catalog.Course("ml", "Machine Learning", "ml", "ML")})
    docs = catalog.documents_from_keys(cat, [
        "ml/lecture/2.1_kNN.pdf", "ml/exercise/sheet_03.pdf", "ml/exercise/sheet_03_solution.pdf",
        "robotics/reading/book.pdf"])  # unknown course: not a document (ingest rejects it)
    by_id = {d.id: d for d in docs}
    assert set(by_id) == {"ml/2.1", "ml/exercise/sheet-03"}
    assert by_id["ml/2.1"].raw_key == "ml/lecture/2.1_kNN.pdf"
    sheet = by_id["ml/exercise/sheet-03"]
    assert sheet.raw_key == "ml/exercise/sheet_03.pdf" and sheet.solution_raw_key == "ml/exercise/sheet_03_solution.pdf"
    assert catalog.resolve_course(cat, "robotics") is None


def test_base_material_lists_all_base_courses():
    import tomllib

    base = tomllib.loads(config.BASE_FILE.read_text())
    cat = catalog.Catalog({}, base)
    ids = [d.id for d in cat.documents(["ml", "i2dl", "dbs"], list(catalog.KINDS), config.DATA_DIR)]
    if not (config.DATA_DIR / base["ml"]["folder"]).exists():
        pytest.skip("mock-data not available")
    assert "ml/2.1" in ids and "i2dl/6" in ids and "dbs/1" in ids and "dbs/6" in ids
    assert "ml/reading/cs229-linalg" in ids and "i2dl/exercise/ss-2024-solutions-anon" in ids


# ---------- schemas ----------


# ---------- lecture stats ----------

def test_informativity_excludes_organizational_pages():
    from pipeline.lecture_stats import informativity

    pages = [{"page": 1, "category": "organizational", "new_information": "none", "note": "title"},
             {"page": 2, "category": "structure", "new_information": "none", "note": "outline"},
             {"page": 3, "category": "content", "new_information": "much", "note": ""},
             {"page": 4, "category": "content", "new_information": "some", "note": ""},
             {"page": 5, "category": "recap", "new_information": "little", "note": "summary"},
             {"page": 6, "category": "content", "new_information": "much", "note": ""}]
    res = informativity(pages, 6, skip={6})
    assert res["pages_counted"] == 4 and res["pages_excluded_organizational"] == 2
    assert res["raw"] == 0.5 and res["stars"] == 3.0  # mean (0 + 1 + 2/3 + 1/3) / 4
    assert [p["page"] for p in res["pages_without_new_information"]] == [2]


def test_self_containedness_weights_core_concepts():
    from pipeline.lecture_stats import concept_score, self_containedness

    full = {"name": "k-NN", "first_page": 2, "last_page": 9, "role": "core", "defined": "yes", "motivated": "yes",
            "derivation": "not_applicable", "notation": "defined", "example": "yes", "self_contained": "yes",
            "missing_prerequisites": [], "gap": ""}
    weak = {**full, "name": "Curse of dimensionality", "role": "supporting", "defined": "partly", "motivated": "no",
            "derivation": "result_only", "notation": "partly", "example": "no", "self_contained": "partly",
            "missing_prerequisites": ["hypersphere volume"], "gap": "volume formula is not derived"}
    assert concept_score(full) == 1.0
    assert concept_score(weak) == (0.5 + 0 + 0 + 0.5 + 0 + 0.5) / 6
    res = self_containedness([full, weak])
    assert res["raw"] == round((2 * 1.0 + 0.25) / 3, 3) and res["stars"] == 4.0  # 1 + 4 * 0.75
    assert res["weakest"][0]["name"] == "Curse of dimensionality"
    assert res["assumed_prerequisites"] == ["hypersphere volume"]


def test_stats_schemas_are_closed():
    from pipeline.lecture_stats import ConceptAudit, PageAudit, ScoreNotes

    for model in (PageAudit, ConceptAudit, ScoreNotes):
        schema = model.model_json_schema()
        objects = [schema, *schema.get("$defs", {}).values()]
        assert all(o.get("additionalProperties") is False for o in objects if o.get("type") == "object")


def test_stars():
    from pipeline.lecture_stats import star_text, stars

    assert [stars(x) for x in (0, 0.06, 0.1, 0.5, 0.667, 0.78, 1)] == [1, 1, 1.5, 3, 3.5, 4, 5]
    assert star_text(3.5) == "★★★½☆ (3.5/5)" and star_text(5.0) == "★★★★★ (5/5)" and star_text(None) == "–"


# ---------- summarizer v2 ----------

def test_parse_blocks_maps_excerpt_pages_and_clamps():
    from pipeline.summarize import parse_blocks

    text = ("### 1-NN algorithm {p. 1–3}\nbody a\n\n### Weighted k-NN {p. 5}\nbody b\n\n"
            "### Regression {pp. 7-40}\nbody c\n\n### No tag\nbody d")
    blocks = parse_blocks(text, offset=1, start=2, end=15)  # excerpt page 1 = lecture page 2
    assert [(b["heading"], b["start"], b["end"], b["tagged"]) for b in blocks] == [
        ("1-NN algorithm", 2, 4, True), ("Weighted k-NN", 6, 6, True), ("Regression", 8, 15, True),
        ("No tag", 2, 15, False)]
    assert blocks[0]["markdown"] == "body a"


def test_parse_blocks_keeps_text_before_first_heading():
    from pipeline.summarize import parse_blocks

    blocks = parse_blocks("intro\n\n### A {p. 2}\nx", offset=0, start=1, end=5)
    assert blocks[0] == {"heading": "", "start": 1, "end": 5, "markdown": "intro", "tagged": False}
    assert blocks[1]["start"] == 2


# ---------- concept builder ----------


def test_term_key():
    assert catalog.term_key("Validation sets") == catalog.term_key("validation set") == "validation set"
    assert catalog.term_key("i.i.d.") == "i i d"


def test_resolve_terms_matches_existing_terms_and_merges():
    from pipeline.concepts import resolve_terms

    index = {catalog.term_key(n): {"name": "Validation set", "definition": "held-out data …"}
             for n in ("Validation set", "dev set")}
    terms = [{"term": "Dev set", "aliases": [], "definition": "data for tuning", "section": 2, "concept": "eval"},
             {"term": "validation sets", "aliases": [], "definition": "dup", "section": 2, "concept": ""},
             {"term": "Voronoi tessellation", "aliases": ["Voronoi diagram"], "definition": "cells", "section": 9,
              "concept": ""}]
    out = resolve_terms(terms, "ml/2.1", {1, 2}, index)
    assert [t["name"] for t in out] == ["Validation set", "Voronoi tessellation"]
    assert out[0]["known"] and out[0]["concept"] == "eval" and out[0]["section_id"] == "ml/2.1#02"
    assert not out[1]["known"] and out[1]["section_id"] == "ml/2.1#01"


# ---------- concept graph on the fly ----------

GRAPH = {"machine-learning": {"label": "Machine Learning", "level": "field", "parent": None},
         "supervised-learning": {"label": "Supervised Learning", "level": "area", "parent": "machine-learning"}}


def test_plan_new_resolves_parents_and_dedupes():
    from pipeline.concepts import plan_new

    new = [{"label": "Databases", "level": "field", "parent": "", "definition": "d"},
           {"label": "Query Languages", "level": "area", "parent": "Databases", "definition": ""},
           {"label": "SQL", "level": "topic", "parent": "query languages", "definition": ""},
           {"label": "k-Nearest Neighbors", "level": "concept", "parent": "supervised-learning", "definition": ""},
           {"label": "supervised learning", "level": "area", "parent": "", "definition": ""},  # exists already
           {"label": "SQL", "level": "topic", "parent": "", "definition": ""}]  # duplicate in the same answer
    create, by_key = plan_new(new, GRAPH)
    assert [(c["id"], c["parent"]) for c in create] == [
        ("databases", None), ("query-languages", "databases"), ("sql", "query-languages"),
        ("k-nearest-neighbors", "supervised-learning")]
    assert by_key[catalog.term_key("Supervised learning")] == "supervised-learning"


def test_plan_new_unique_ids_and_cycles():
    from pipeline.concepts import plan_new

    nodes = {"sql": {"label": "Structured Query Language", "level": "topic", "parent": None}}
    create, _ = plan_new([{"label": "SQL", "level": "topic", "parent": "B", "definition": ""},
                          {"label": "B", "level": "topic", "parent": "SQL", "definition": ""}], nodes)
    assert create[0]["id"] == "sql-2"
    assert sum(1 for c in create if c["parent"] is None) == 1  # the cycle is cut


def test_root_agent_only_with_several_top_nodes():
    from pipeline.concepts import needs_root

    assert not needs_root([]) and not needs_root([{"id": "machine-learning"}])
    assert needs_root([{"id": "machine-learning"}, {"id": "databases"}])
    assert needs_root([{"id": "computer-science"}], new_field=True)  # review where a new field belongs


def test_graph_text_is_a_tree_listing():
    from pipeline.concepts import graph_text

    text = graph_text(GRAPH)
    assert text.splitlines()[1:] == ["machine-learning | Machine Learning | field | -",
                                     "supervised-learning | Supervised Learning | area | machine-learning"]
    assert "empty" in graph_text({})


def test_agent_schemas_are_closed():
    from pipeline.concepts import DocConcepts, RootFix
    from pipeline.structure import LectureOutline

    for model in (DocConcepts, RootFix, LectureOutline):
        schema = model.model_json_schema()
        objects = [schema, *schema.get("$defs", {}).values()]
        assert all(o.get("additionalProperties") is False for o in objects if o.get("type") == "object")


def test_structure_sections_from_outline():
    from pipeline.structure import LectureOutline, Part, sections_from

    out = LectureOutline(lecture_title="k-NN", course_title="ML", course_label="ML",
                         sections=[Part(page=2, first_slide_title="", title="Classification"),
                                   Part(page=16, first_slide_title="", title="Choosing k")])
    assert [(s.start, s.end) for s in sections_from(out, 34)] == [(2, 15), (16, 34)]
    empty = LectureOutline(lecture_title="k-NN", course_title="", course_label="", sections=[])
    assert [(s.title, s.start, s.end) for s in sections_from(empty, 34)] == [("k-NN", 1, 34)]


def test_generated_concept_page():
    from pipeline.wiki import generated_concept_page

    info = {"label": "Computer Science", "definition": "The study of computation.", "children": [
        {"id": "machine-learning", "label": "Machine Learning"}, {"id": "databases", "label": "Databases"}],
        "sections": [], "uses": [], "used_by": []}
    md = generated_concept_page("computer-science", info)
    assert md.startswith("# Computer Science\n") and "- [Databases](concept/databases)\n- [Machine Learning]" in md


def test_parse_key():
    assert catalog.parse_key("ml/lecture/2.1_kNN.pdf") == ("ml", "lecture", "2.1_kNN.pdf")
    assert catalog.parse_key("Maschinelles Lernen (TUM)/Exercises/a/b.PDF") == (
        "Maschinelles Lernen (TUM)", "exercise", "a/b.PDF")
    assert catalog.parse_key("ml/2.1_kNN.pdf") is None  # no kind folder
    assert catalog.parse_key("ml/slides/x.pdf") is None
    assert catalog.parse_key("ml/lecture/notes.txt") is None


def test_exercise_chunks():
    from pipeline import raw

    secs = catalog.outline_sections("Exam", 20, [], single_max=raw.EXERCISE_CHUNK + 1, max_pages=raw.EXERCISE_CHUNK)
    assert [(s.start, s.end) for s in secs] == [(1, 4), (5, 8), (9, 12), (13, 16), (17, 20)]
    short = catalog.outline_sections("Sheet", 5, [], single_max=raw.EXERCISE_CHUNK + 1, max_pages=raw.EXERCISE_CHUNK)
    assert [(s.start, s.end) for s in short] == [(1, 5)]


def test_queue_settles_by_etag(monkeypatch):
    from datetime import UTC, datetime, timedelta

    from pipeline import ingest

    old = datetime.now(UTC) - timedelta(hours=1)
    listing = [{"Key": "ml/lecture/a.pdf", "ETag": "1", "Size": 10, "LastModified": old}]
    monkeypatch.setattr(ingest, "list_keys", lambda bucket, prefix="": [dict(o) for o in listing])
    monkeypatch.setattr(ingest.time, "sleep", lambda s: None)
    ingest._seen.clear()
    assert ingest.pending(0)[0] == ["ml/lecture/a.pdf"]  # first poll looks twice
    listing.append({"Key": "ml/lecture/b.pdf", "ETag": "2", "Size": 5, "LastModified": old})
    ready, settling, _ = ingest.pending(0)
    assert ready == ["ml/lecture/a.pdf"] and settling == ["ml/lecture/b.pdf"]  # new: next poll
    listing[1]["ETag"] = "3"  # changed again
    assert ingest.pending(0)[1] == ["ml/lecture/b.pdf"]
    assert ingest.pending(0)[0] == ["ml/lecture/a.pdf", "ml/lecture/b.pdf"]




def test_material_belongs_to_its_lecture():
    cat = catalog.Catalog({"ml": catalog.Course("ml", "Machine Learning", "ml", "ML")})
    docs = catalog.documents_from_keys(cat, [
        "ml/lecture/2.1_kNN.pdf",
        "ml/exercise/2.1/sheet.pdf", "ml/exercise/2.1/sheet_solution.pdf",   # exercise box, uploaded with 2.1
        "ml/exercise/3/sheet.pdf",                                           # same file name, other lecture
        "ml/reading/2.1/bishop_ch2.pdf",                                     # reading box
        "ml/exercise/Old exams/exam_2019.pdf"])                              # course-wide (base material)
    by_id = {d.id: d for d in docs}
    assert by_id["ml/exercise/2-1-sheet"].lecture == "ml/2.1"
    assert by_id["ml/exercise/2-1-sheet"].solution_raw_key == "ml/exercise/2.1/sheet_solution.pdf"
    assert by_id["ml/exercise/3-sheet"].lecture == "ml/3" and by_id["ml/exercise/3-sheet"].solution_raw_key is None
    assert by_id["ml/reading/2-1-bishop-ch2"].lecture == "ml/2.1"
    assert by_id["ml/exercise/exam-2019"].lecture is None


def test_upload_plan_uses_the_three_sections(tmp_path, monkeypatch):
    from pipeline import upload

    for name in ("2.1_kNN.pdf", "sheet.pdf", "sheet_solution.pdf", "ch2.pdf"):
        (tmp_path / name).write_bytes(b"%PDF")
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    cat = catalog.Catalog({"ml": catalog.Course("ml", "Machine Learning", "ml", "ML")})
    keys = [k for _, k in upload.upload_plan(cat, "ml", "2.1_kNN.pdf", None, ["sheet.pdf"], ["sheet_solution.pdf"],
                                           ["ch2.pdf"])]
    assert keys == ["ml/lecture/2.1_kNN.pdf", "ml/exercise/2.1/sheet.pdf", "ml/exercise/2.1/sheet_solution.pdf",
                    "ml/reading/2.1/ch2.pdf"]
    with pytest.raises(SystemExit):
        upload.upload_plan(cat, "ml", None, None, [], [], ["ch2.pdf"])  # reading needs its lecture


def test_page_writer_additions_are_merged():
    from pipeline.wiki import merge_topics, parse_topics, render_concept

    info = {"label": "k-NN", "definition": "", "children": [], "uses": [{"id": "dist", "label": "Distance"}],
            "used_by": [], "sections": []}
    md = render_concept(info, "Classify by the k nearest points.", [{"heading": "Algorithm", "markdown": "a [L 1](<x>)"}])
    topics = parse_topics(md)
    assert topics == [{"heading": "Algorithm", "markdown": "a [L 1](<x>)"}]
    merged = merge_topics(topics, [{"topic": "algorithm", "markdown": "b [L 2](<y>)"},
                                   {"topic": "Choosing k", "markdown": "c"}, {"topic": "Empty", "markdown": " "}])
    assert [t["heading"] for t in merged] == ["Algorithm", "Choosing k"]
    assert merged[0]["markdown"] == "a [L 1](<x>)\n\nb [L 2](<y>)"
    out = render_concept(info, "Classify by the k nearest points.", merged)
    assert "## Related\n\n- Uses: [Distance](concept/dist)" in out and out.index("### Choosing k") < out.index("## Related")


def test_related_resolution_dedupes_symmetric_kinds():
    from pipeline.concepts import resolve_related

    ids = {"resnet", "cnn", "lasso", "ridge"}
    rels = [{"a": "resnet", "b": "cnn", "kind": "extends", "label": "adds skip connections to"},
            {"a": "lasso", "b": "ridge", "kind": "alternative_to", "label": "L1 instead of L2"},
            {"a": "ridge", "b": "lasso", "kind": "alternative_to", "label": "dup"},
            {"a": "cnn", "b": "cnn", "kind": "extends", "label": "self"},
            {"a": "unknown", "b": "cnn", "kind": "combines", "label": "x"}]
    out = resolve_related(rels, ids, {})
    assert [(r["a"], r["b"], r["kind"]) for r in out] == [("resnet", "cnn", "extends"), ("lasso", "ridge", "alternative_to")]


def test_structure_snaps_starts_to_slide_titles():
    from pipeline.structure import LectureOutline, Part, sections_from

    heads = ["Machine Learning", "Iris dataset", "Iris dataset", "k-NN classification", "k-NN classification",
             "k-NN regression", "k-NN regression", "Choosing k", "Using validation set to choose k", "Distance measures"]
    out = LectureOutline(lecture_title="k-NN", course_title="", course_label="", sections=[
        Part(page=2, first_slide_title="Iris dataset", title="Motivation"),
        Part(page=5, first_slide_title="k-NN classification", title="Classification"),   # inside the run -> 4
        Part(page=6, first_slide_title="Choosing k", title="Choosing k"),                # drifted -> 8
        Part(page=9, first_slide_title="Distance Measures", title="Distances")])          # case-insensitive -> 10
    assert [s.start for s in sections_from(out, 10, heads)] == [2, 4, 8, 10]


def test_structure_start_follows_the_section_title():
    from pipeline.structure import LectureOutline, Part, sections_from

    heads = ["Title", "k-NN classification", "k-NN classification", "k-NN regression", "k-NN regression",
             "Choosing k", "Measuring classification performance", "Distance measures"]
    out = LectureOutline(lecture_title="k-NN", course_title="", course_label="", sections=[
        Part(page=2, first_slide_title="k-NN classification", title="k-NN classification and regression"),
        Part(page=4, first_slide_title="k-NN regression", title="Choosing k and measuring performance"),
        Part(page=8, first_slide_title="Distance measures", title="Distance measures")])
    assert [(s.start, s.end) for s in sections_from(out, 8, heads)] == [(2, 5), (6, 7), (8, 8)]
