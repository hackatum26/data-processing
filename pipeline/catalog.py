"""Courses and documents, built only from what is uploaded (no external wiki).

The wiki's courses are registered from its base material (base.toml, mock-data) in MongoDB `courses`
{_id, folder, title, label} (title / label are then named by the structure agent from the first lecture). Uploads go to
queue/{course id}/{lecture|exercise|reading}/…pdf and are only accepted for an existing course id. Lecture numbers come from the file names (2.1_kNN.pdf -> 2.1, dbs1_03.pdf -> 3).
`base.toml` lists the wiki's base material (mock-data) that the command `base` uploads.
"""

import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from . import config


@dataclass
class Course:
    id: str
    title: str
    folder: str  # folder name in the queue bucket
    label: str = ""  # short name for slide links, e.g. "ML", "DBS"

    def __post_init__(self):
        self.label = self.label or default_label(self.folder)


def default_label(folder: str) -> str:
    words = re.findall(r"[A-Za-z0-9]+", folder)
    if len(words) == 1:
        return words[0].upper() if len(words[0]) <= 5 else words[0][:3].upper()
    return "".join(w[0] for w in words if w[0].isalpha()).upper()[:5] or slug(folder).upper()[:5]


@dataclass
class Section:
    index: int  # 1-based position in the document
    title: str
    start: int
    end: int | None = None


KINDS = ("lecture", "exercise", "reading")


@dataclass
class Document:
    course: str
    no: str  # lecture number ("2.1") or file slug for exercise / reading
    title: str
    pdf_rel: str  # {kind}/{file} inside the course folder
    sections: list[Section] = field(default_factory=list)
    kind: str = "lecture"
    solution_rel: str | None = None  # exercise: paired solution PDF
    raw_key: str = ""  # key in the queue / raw buckets ({course folder}/{kind}/{file})
    solution_raw_key: str | None = None
    lecture: str | None = None  # exercise / reading: the lecture it belongs to ("ml/2.1"); None = whole course
    source: str = "upload"  # "base" (mock-data, uploaded by `base`) or "upload" (added by a professor)

    @property
    def id(self) -> str:
        return f"{self.course}/{self.no}" if self.kind == "lecture" else f"{self.course}/{self.kind}/{self.no}"


@dataclass
class Catalog:
    courses: dict[str, Course]
    base: dict[str, dict] = field(default_factory=dict)  # base.toml: course id -> {folder, lecture, exercise, …}

    def documents(self, courses: list[str], kinds: list[str], data_dir: Path) -> list[Document]:
        """Base material (mock-data) as listed in base.toml (course id -> folder + globs per kind)."""
        out: list[Document] = []
        for cid in courses:
            src = self.base.get(cid)
            if src is None:
                raise SystemExit(f"Unknown course {cid!r} in base.toml: known are {', '.join(self.base)}")
            folder = data_dir / src["folder"]
            for kind in kinds:
                files = sorted({str(p.relative_to(folder)) for g in src.get(kind, []) for p in folder.glob(g)
                                if p.suffix.lower() == ".pdf"})
                if kind == "lecture":
                    out += [lecture_document(cid, f) for f in files]
                else:
                    out += documents_from_files(cid, kind, files)
        return out

    def select(self, docs: list[Document], only: list[str] | None = None, limit: int | None = None) -> list[Document]:
        docs = [d for d in docs if not only or any(d.id == o or d.id.startswith(o.rstrip("/") + "/") for o in only)]
        return docs[:limit] if limit else docs


def load_courses() -> dict[str, Course]:
    from pymongo import MongoClient

    courses = {}
    try:
        for c in MongoClient(config.MONGO_URI, serverSelectionTimeoutMS=3000)[config.MONGO_DB]["courses"].find():
            courses[c["_id"]] = Course(c["_id"], c.get("title") or c["folder"], c["folder"], c.get("label") or "")
    except Exception:  # noqa: BLE001, S110 - no database (unit tests): empty registry
        pass
    return courses


def refresh(cat: Catalog) -> None:
    """Pick up courses registered meanwhile (e.g. by `base` from another process)."""
    for cid, c in load_courses().items():
        cat.courses.setdefault(cid, c)


def load() -> Catalog:
    """Courses from MongoDB `courses` + the base material list base.toml."""
    base = tomllib.loads(config.BASE_FILE.read_text()) if config.BASE_FILE.exists() else {}
    return Catalog(load_courses(), base)


def term_key(name: str) -> str:
    """Normalized name for matching: lower case, only letters / digits, simple plural stripped."""
    key = re.sub(r"[^a-z0-9]+", " ", name.lower()).strip()
    return re.sub(r"(?<=[a-z]{3})s\b", "", key)


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def lecture_no(stem: str) -> str:
    """Lecture number from a file name: '2.1_kNN' -> 2.1, '2.Linear' -> 2, 'dbs1_03' -> 3, else a slug."""
    if m := re.match(r"^(\d+(?:\.\d+)*)", stem):
        return m.group(1).rstrip(".")
    if nums := re.findall(r"\d+", stem):
        return str(int(nums[-1]))
    return slug(stem)


def lecture_document(course: str, file: str, raw_key: str = "") -> Document:
    stem = Path(file).stem
    title = re.sub(r"^[\d._\s-]+", "", stem).replace("_", " ").strip() or stem
    return Document(course, lecture_no(stem), title, f"lecture/{file}" if raw_key else file, kind="lecture",
                    raw_key=raw_key)


# ---------- exercises: solution pairing ----------

_SOLUTION = re.compile(r"solutions?|soln|answers?|l(?:ö|oe)sung(?:en)?|with_solution", re.IGNORECASE)


def _tokens(rel: str) -> set[str]:
    stem = Path(rel).stem
    words = re.findall(r"[a-z]+|\d+", _SOLUTION.sub(" ", stem.lower()))
    return {w for w in words if w not in {"exercise", "exam", "sheet", "a", "b", "the", "with"}} | set(
        re.findall(r"\d+", stem))


def _base(rel: str) -> str:
    """'2.1/sheet_solution.pdf' -> '2.1/sheet' (name without the solution word)."""
    p = Path(rel)
    return str(p.parent / re.sub(r"[\s_-]+$|^[\s_-]+", "", _SOLUTION.sub("", p.stem)).lower())


def is_solution(rel: str) -> bool:
    return any(_SOLUTION.search(part) for part in Path(rel).with_suffix("").parts[-2:])


def pair_solutions(files: list[str]) -> list[tuple[str, str | None]]:
    """[(problem, solution or None)]. A solution file (solution word in its name or folder) is paired with the problem
    file whose numbers it contains and whose name is most similar; a solution without a match stays on its own
    (it usually repeats the questions)."""
    problems = [f for f in files if not is_solution(f)]
    solutions = [f for f in files if is_solution(f)]
    paired: dict[str, str] = {}
    alone: list[str] = []

    def digits(rel: str) -> set[str]:
        return set(re.findall(r"\d+", Path(rel).stem))

    for sol in solutions:
        ts = _tokens(sol)
        candidates = [p for p in problems if p not in paired and digits(p) <= digits(sol)
                      and (_tokens(p) & ts or _base(p) == _base(sol))]
        best = max(candidates, key=lambda p: (_base(p) == _base(sol), len(_tokens(p) & ts) / max(1, len(_tokens(p) | ts))),
                   default=None)
        if best:
            paired[best] = sol
        else:
            alone.append(sol)
    return sorted([(p, paired.get(p)) for p in problems] + [(s, None) for s in alone])


_LECTURE_DIR = re.compile(r"^\d+(?:\.\d+)*$")


def lecture_of(rel: str) -> str | None:
    """Exercise / reading path '2.1/sheet.pdf' -> lecture number '2.1'; course-wide material -> None."""
    first = rel.split("/")[0]
    return first if "/" in rel and _LECTURE_DIR.match(first) else None


def documents_from_files(course: str, kind: str, files: list[str]) -> list[Document]:
    """Exercise / reading documents from file paths (exercises paired with their solutions, within the same lecture
    folder). Material in a folder named after a lecture number ({kind}/2.1/…) belongs to that lecture."""
    by_lecture: dict[str | None, list[str]] = {}
    for f in files:
        by_lecture.setdefault(lecture_of(f), []).append(f)
    out = []
    for no, group in sorted(by_lecture.items(), key=lambda kv: kv[0] or ""):
        pairs = pair_solutions(group) if kind == "exercise" else [(f, None) for f in group]
        for f, sol in pairs:
            stem = Path(f).stem
            out.append(Document(course, slug(f"{no}-{stem}" if no else stem), stem.replace("_", " "), f, kind=kind,
                                solution_rel=sol, lecture=f"{course}/{no}" if no else None))
    return out


# ---------- documents from the queue bucket ----------

KIND_DIRS = {"lecture": "lecture", "lectures": "lecture", "exercise": "exercise", "exercises": "exercise",
             "reading": "reading", "readings": "reading"}


def parse_key(key: str) -> tuple[str, str, str] | None:
    """'{course}/{lecture|exercise|reading}/{path}.pdf' -> (course folder, kind, path); None if the key doesn't fit."""
    parts = key.split("/")
    if len(parts) < 3 or not key.lower().endswith(".pdf") or parts[1].lower() not in KIND_DIRS:
        return None
    return parts[0], KIND_DIRS[parts[1].lower()], "/".join(parts[2:])


def resolve_course(cat: Catalog, folder: str) -> Course | None:
    """Existing course for a queue folder (its id); None for an unknown course."""
    cid = slug(folder)
    return next((c for c in cat.courses.values() if cid == c.id or folder.lower() == c.folder.lower()), None)


def documents_from_keys(cat: Catalog, keys: list[str]) -> list[Document]:
    """Documents for bucket keys; raw_key = the bucket key, pdf_rel = {kind}/{file}."""
    groups: dict[tuple[str, str], list[str]] = {}
    for key in keys:
        if parsed := parse_key(key):
            groups.setdefault(parsed[:2], []).append(parsed[2])
    out: list[Document] = []
    for (folder, kind), files in sorted(groups.items()):
        course = resolve_course(cat, folder)
        if course is None:
            continue  # unknown course: rejected by ingest
        if kind == "lecture":
            out += [lecture_document(course.id, f, raw_key=f"{folder}/{kind}/{f}") for f in sorted(files)]
            continue
        for d in documents_from_files(course.id, kind, files):
            d.raw_key = f"{folder}/{kind}/{d.pdf_rel}"
            d.solution_raw_key = f"{folder}/{kind}/{d.solution_rel}" if d.solution_rel else None
            d.pdf_rel = f"{kind}/{d.pdf_rel}"
            d.solution_rel = f"{kind}/{d.solution_rel}" if d.solution_rel else None
            out.append(d)
    return out


# ---------- sections of exercises / reading (lectures get theirs from the structure agent) ----------

_SKIP_TITLES = re.compile(
    r"^(cover|title page|copyright|preface|foreword|vorwort.*|acknowledg.*|(table of )?contents|inhalt(sverzeichnis)?|"
    r"mathematical notation|index|sachverzeichnis|stichwortverzeichnis|bibliography|references|literatur(verzeichnis)?)$",
    re.IGNORECASE,
)


def outline_sections(title: str, pages: int, outline: list[tuple[int, int, str]],
                     single_max: int = 30, max_pages: int = 40) -> list[Section]:
    """Sections for an exercise / reading PDF. outline = [(depth, start_page, title)] from the PDF bookmarks.
    <= single_max pages -> one section. Else outline entries (going one level deeper where an entry is too long),
    and fixed page chunks where there is no outline. Every section has at most max_pages pages."""
    if pages <= single_max:
        return [Section(1, title, 1, pages)]
    starts: list[tuple[int, str]] = []

    def entries(depth: int, lo: int, hi: int):
        return [(p, t) for d, p, t in outline if d == depth and lo <= p <= hi]

    def add(depth: int, lo: int, hi: int):
        level = sorted(entries(depth, lo, hi))
        if not level:
            starts.append((lo, ""))
            return
        if level[0][0] > lo:
            starts.append((lo, ""))
        for i, (p, t) in enumerate(level):
            end = level[i + 1][0] - 1 if i + 1 < len(level) else hi
            if end - p + 1 > max_pages and entries(depth + 1, p, end):
                add(depth + 1, p, end)
            else:
                starts.append((p, t))

    add(0, 1, pages)
    out: list[Section] = []
    starts = sorted({p: t for p, t in reversed(starts)}.items())
    for i, (p, t) in enumerate(starts):
        end = starts[i + 1][0] - 1 if i + 1 < len(starts) else pages
        name = re.sub(r"\s+", " ", t).strip()
        if _SKIP_TITLES.match(re.sub(r"^(?:[\d.]+|[IVX]+\.?)\s+", "", name)) or (not name and i == 0 and end - p < 4 and outline):
            continue  # front / back matter
        name = name or title
        for a in range(p, end + 1, max_pages):  # chunk long entries
            b = min(a + max_pages - 1, end)
            out.append(Section(len(out) + 1, name if (a, b) == (p, end) else f"{name} (pages {a}–{b})", a, b))
    return out


def with_ranges(starts: list[tuple[int, str]], pages: int) -> list[Section]:
    """[(first page, title)] -> sections up to the next start; pages before the first start (title page) are left out."""
    starts = sorted({p: t for p, t in starts if 1 <= p <= pages}.items())
    return [Section(i + 1, t, p, (starts[i + 1][0] - 1) if i + 1 < len(starts) else pages)
            for i, (p, t) in enumerate(starts)]


def slide_link(label: str, name: str, raw_key: str, start: int, end: int) -> str:
    """[ML 2.1, S. 4–8](<ml/lecture/2.1_kNN.pdf#page=4>); the target is the PDF's key in the raw bucket."""
    pages = f"S. {start}" if start == end else f"S. {start}–{end}"
    return f"[{label} {name}, {pages}](<{raw_key}#page={start}>)"
