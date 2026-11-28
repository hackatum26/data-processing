"""Unit tests without network or databases. Catalog tests need the wiki (WIKI_DIR, default ../ML-resources/content)."""

import base64
from datetime import UTC, datetime

import pytest
from botocore.exceptions import ClientError

from pipeline import catalog, config
from pipeline.llm import base
from pipeline.llm.bedrock import BedrockProvider, key_info

wiki = pytest.mark.skipif(not (config.WIKI_DIR / "tree.txt").exists(), reason="wiki not available")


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


# ---------- wiki catalog ----------

@wiki
def test_catalog_lectures_and_sections():
    cat = catalog.load()
    lec = next(d for d in cat.lectures if d.id == "ml/2.1")
    assert [s.start for s in lec.sections] == [2, 16, 20, 28]
    ranges = catalog.with_ranges(lec, 34)
    assert (ranges[0].start, ranges[0].end, ranges[-1].end) == (2, 15, 34)


@wiki
def test_catalog_tree():
    cat = catalog.load()
    assert len(cat.nodes) == 119
    assert cat.nodes["knn"].parent == "cml" and cat.nodes["ce"].parent == "loss"


@wiki
def test_catalog_gold_links():
    cat = catalog.load()
    lec = next(d for d in cat.lectures if d.id == "ml/2.1")
    knn = [sorted(g.pages) for g in cat.gold_for(lec) if g.box_id == "knn"]
    assert [4, 5, 6, 7, 8] in knn and [10, 11, 12, 13] in knn


def test_slide_link_format():
    course = catalog.Course("ml", "Maschinelles Lernen", "Maschinelles Lernen (TUM)")
    lec = catalog.Document("ml", "2.1", "k-NN", "Lectures/2.1_kNN.pdf", [])
    assert catalog.slide_link(course, lec, 10, 13) == \
        "[ML 2.1, S. 10–13](<Maschinelles Lernen (TUM)/Lectures/2.1_kNN.pdf#page=10>)"


# ---------- schemas ----------

@wiki
def test_concept_schema_is_closed():
    from pipeline.conceptualize import _schema

    schema = _schema(catalog.load()).model_json_schema()
    objects = [schema, *schema.get("$defs", {}).values()]
    assert all(o.get("additionalProperties") is False for o in objects if o.get("type") == "object")
    assert len(schema["$defs"]["ConceptId"]["enum"]) == 119


# ---------- lecture stats ----------

def test_informativity_excludes_organizational_and_skip_pages():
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
    from pipeline.lecture_stats import ConceptAudit, PageAudit

    from pipeline.lecture_stats import ScoreNotes

    from pipeline.lecture_stats import LectureAudit

    for model in (PageAudit, ConceptAudit, ScoreNotes, LectureAudit):
        schema = model.model_json_schema()
        objects = [schema, *schema.get("$defs", {}).values()]
        assert all(o.get("additionalProperties") is False for o in objects if o.get("type") == "object")


@wiki
def test_stats_only_for_slides():
    from pipeline.lecture_stats import eligible

    cat = catalog.load()
    ids = [d.id for d in eligible(cat.documents(["ml", "i2dl"], ["lecture", "exercise"], config.DATA_DIR))]
    assert "ml/2.1" in ids and "i2dl/Notes" not in ids and not any("/exercise/" in i for i in ids)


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


@wiki
def test_section_boxes_use_wiki_key_point_headings():
    cat = catalog.load()
    boxes = catalog.section_boxes(cat, "Maschinelles Lernen (TUM)/Lectures/2.1_kNN.pdf", 16, 19)
    by_id = {b: heads for b, _, heads in boxes}
    assert "Choosing k" in by_id["knn"] and "eval" in by_id


# ---------- concept builder ----------

@wiki
def test_glossary_parser_reads_wiki_glossary():
    cat = catalog.load()
    assert len(cat.glossary) >= 150
    val = next(t for t in cat.glossary if t.term == "Validation set")
    assert "dev set" in val.aliases and val.definition.startswith("held-out data")


def test_term_key():
    assert catalog.term_key("Validation sets") == catalog.term_key("validation set") == "validation set"
    assert catalog.term_key("i.i.d.") == "i i d"


def test_resolve_terms_matches_glossary_and_merges():
    from pipeline.concepts import resolve_terms

    index = {catalog.term_key(n): catalog.GlossaryTerm("Validation set", ["dev set"], "held-out data …")
             for n in ("Validation set", "dev set")}
    terms = [{"term": "Dev set", "aliases": [], "definition": "data for tuning", "section": 2, "concept_id": "eval"},
             {"term": "validation sets", "aliases": [], "definition": "dup", "section": 2, "concept_id": "none"},
             {"term": "Voronoi tessellation", "aliases": ["Voronoi diagram"], "definition": "cells", "section": 9,
              "concept_id": "none"}]
    out = resolve_terms(terms, "ml/2.1", {1, 2}, index)
    assert [t["name"] for t in out] == ["Validation set", "Voronoi tessellation"]
    assert out[0]["known"] and out[0]["concept_id"] == "eval" and out[0]["section_id"] == "ml/2.1#02"
    assert not out[1]["known"] and out[1]["section_id"] == "ml/2.1#01" and out[1]["concept_id"] is None


@wiki
def test_concept_builder_schema_is_closed():
    from pipeline.concepts import _schema

    schema = _schema(catalog.load()).model_json_schema()
    objects = [schema, *schema.get("$defs", {}).values()]
    assert all(o.get("additionalProperties") is False for o in objects if o.get("type") == "object")
    assert "none" in schema["$defs"]["AnyIdOrNone"]["enum"]


def test_parse_key():
    assert catalog.parse_key("ml/lecture/2.1_kNN.pdf") == ("ml", "lecture", "2.1_kNN.pdf")
    assert catalog.parse_key("Maschinelles Lernen (TUM)/Exercises/a/b.PDF") == (
        "Maschinelles Lernen (TUM)", "exercise", "a/b.PDF")
    assert catalog.parse_key("ml/2.1_kNN.pdf") is None  # no kind folder
    assert catalog.parse_key("ml/slides/x.pdf") is None
    assert catalog.parse_key("ml/lecture/notes.txt") is None


@wiki
def test_documents_from_keys_match_wiki():
    cat = catalog.load()
    docs = catalog.documents_from_keys(cat, [
        "ml/lecture/2.1_kNN.pdf",                      # wiki lecture -> id, sections, wiki path
        "Maschinelles Lernen (TUM)/lecture/new_topic.pdf",  # course by folder name, unknown lecture
        "ml/exercise/sheet_03.pdf", "ml/exercise/sheet_03_solution.pdf",
        "Robotics/reading/book.pdf",                   # course not in the wiki
    ])
    by_id = {d.id: d for d in docs}
    knn = by_id["ml/2.1"]
    assert knn.pdf_rel == "Lectures/2.1_kNN.pdf" and knn.sections and knn.raw_key == "ml/lecture/2.1_kNN.pdf"
    assert "ml/new-topic" in by_id and by_id["ml/new-topic"].raw_key.startswith("Maschinelles Lernen (TUM)/lecture/")
    sheet = next(d for d in docs if d.kind == "exercise")
    assert sheet.raw_key == "ml/exercise/sheet_03.pdf" and sheet.solution_raw_key == "ml/exercise/sheet_03_solution.pdf"
    assert any(d.course == "robotics" and d.kind == "reading" for d in docs)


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


@wiki
def test_exercise_prompt_covers_problems_starting_in_chunk():
    from pipeline.summarize import _prompt

    cat = catalog.load()
    doc = {"course": "ml", "kind": "exercise", "no": "x", "title": "Exam", "pdf_path": "x/y.pdf", "problem": {"pages": 4}}
    text = _prompt(cat, doc, catalog.Section(2, "Exam (pages 5–8)", 5, 8), 5)
    assert "pages 1–4" in text and "page 5 is only there" in text and "official solution file" in text
