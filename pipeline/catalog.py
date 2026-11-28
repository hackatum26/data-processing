"""What goes into the pipeline: wiki content (ML-resources/content) + sources.toml.

Three input kinds per course:
    lecture   slides; sections from the wiki (lectures.txt "§" lines)
    exercise  (optional) exercise sheets, old / mock exams; solution files are paired with their problem file
    reading   (optional) scripts, student notes, books; split into sections by the PDF outline
Wiki formats are documented in the ML-resources README; columns are separated by 2+ spaces (as in its scripts/build.ts).
"""

import re
import tomllib
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path

from . import config

COLS = re.compile(r"\s{2,}")
LINK = re.compile(r"\[([^\]]*)\]\((?:<([^>]+?\.pdf)(?:#page=(\d+))?>|([^)\s<>]+?\.pdf)(?:#page=(\d+))?)\)")
PAGE_RANGE = re.compile(r"S\.\s*(\d+)\s*[–-]\s*(\d+)")


@dataclass
class Course:
    id: str
    title: str
    folder: str
    skip_pages: dict[str, set[int]] = field(default_factory=dict)  # pdf_rel -> pages

    @property
    def label(self) -> str:
        return self.id.upper()  # wiki slide links: [ML 2.1, S. 4–8](...)


@dataclass
class Section:
    index: int  # 1-based position in the lecture
    title: str
    start: int
    end: int | None = None  # filled by with_ranges()


KINDS = ("lecture", "exercise", "reading")


@dataclass
class Document:
    course: str
    no: str  # lecture number ("2.1") or file slug for exercise / reading
    title: str
    pdf_rel: str  # relative to the course folder
    sections: list[Section]  # wiki sections (lectures); exercise / reading get theirs at upload
    box_ids: list[str] = field(default_factory=list)
    kind: str = "lecture"
    solution_rel: str | None = None  # exercise: paired solution PDF
    raw_key: str = ""  # key in the queue / raw buckets ({course dir}/{kind}/{file}); "" for local files
    solution_raw_key: str | None = None

    @property
    def id(self) -> str:
        return f"{self.course}/{self.no}" if self.kind == "lecture" else f"{self.course}/{self.kind}/{self.no}"


Lecture = Document  # wiki lectures are documents of kind "lecture"


@dataclass
class Node:
    id: str
    label: str
    kind: str  # tree | group | concept
    parent: str | None
    group: str | None = None  # [group] colour family for tree nodes


@dataclass
class GoldLink:
    box_id: str
    path: str  # relative to the data folder, e.g. "Maschinelles Lernen (TUM)/Lectures/2.1_kNN.pdf"
    pages: set[int]
    text: str  # paragraph the link belongs to
    heading: str = ""  # "### …" key-point heading above the paragraph ("" outside "## Key points")


@dataclass
class GlossaryTerm:
    term: str
    aliases: list[str]
    definition: str


@dataclass
class Catalog:
    courses: dict[str, Course]
    lectures: list[Lecture]  # from the wiki
    nodes: dict[str, Node]
    related: list[tuple[str, str, str]]
    method_meta: dict[str, dict[str, list[str]]]
    gold: list[GoldLink]

    sources: dict[str, dict[str, list[str]]] = field(default_factory=dict)  # sources.toml: course -> kind -> globs
    glossary: list[GlossaryTerm] = field(default_factory=list)  # wiki methods/glossary.md

    def path(self, doc: Document, rel: str | None = None) -> str:
        return f"{self.courses[doc.course].folder}/{rel or doc.pdf_rel}"

    def documents(self, courses: list[str], kinds: list[str], data_dir: Path) -> list[Document]:
        """Wiki lectures + files matched by sources.toml, in course order. Only files that exist under data_dir."""
        out: list[Document] = []
        for cid in courses:
            course = self.courses.get(cid)
            if course is None:
                raise SystemExit(f"Unknown course {cid!r}: known are {', '.join(self.courses)} (courses.txt)")
            for kind in kinds:
                if kind == "lecture" and any(lec.course == cid for lec in self.lectures):
                    docs = [lec for lec in self.lectures if lec.course == cid]
                else:
                    docs = discover(cid, kind, self.sources.get(cid, {}).get(kind, []), data_dir / course.folder)
                out += [d for d in docs if (data_dir / course.folder / d.pdf_rel).exists()]
        return out

    def select(self, docs: list[Document], only: list[str] | None = None, limit: int | None = None) -> list[Document]:
        docs = [d for d in docs if not only or any(d.id == o or d.id.startswith(o.rstrip("/") + "/") for o in only)]
        return docs[:limit] if limit else docs

    def gold_for(self, doc: Document) -> list[GoldLink]:
        path = self.path(doc)
        return [g for g in self.gold if g.path == path]


def _lines(path: Path):
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.lstrip().startswith("#"):
            yield line


def _pages(spec: str) -> set[int]:
    pages: set[int] = set()
    for part in spec.split(","):
        a, _, b = part.strip().partition("-")
        pages.update(range(int(a), int(b or a) + 1))
    return pages


def parse_courses(path: Path) -> dict[str, Course]:
    courses: dict[str, Course] = {}
    for line in _lines(path):
        if line.startswith("skip-pages "):
            cid, rest = line.removeprefix("skip-pages ").split(":", 1)
            file, spec = rest.strip().rsplit(" ", 1)
            courses[cid.strip()].skip_pages.setdefault(file.strip(), set()).update(_pages(spec))
        elif re.match(r"^(ignore|slides) ", line):
            continue
        else:
            cols = COLS.split(line.strip())
            courses[cols[0]] = Course(cols[0], cols[1], cols[2])
    return courses


def parse_lectures(path: Path) -> list[Lecture]:
    lectures: list[Lecture] = []
    course = None
    for line in _lines(path):
        if line.startswith("course "):
            course = line.split()[1]
        elif line.startswith("  "):
            text = line.strip()
            if m := re.match(r"^§\s*(\d+)\s+(.+)$", text):
                if lectures and lectures[-1].pdf_rel:
                    secs = lectures[-1].sections
                    secs.append(Section(len(secs) + 1, m.group(2).strip(), int(m.group(1))))
        else:
            cols = COLS.split(line.strip())
            no, title, pdf = cols[0], cols[1], cols[2] if len(cols) > 2 else "-"
            boxes = [b.strip() for b in cols[3].split(",")] if len(cols) > 3 else []
            lectures.append(Lecture(course, no, title, "" if pdf == "-" else pdf, [], boxes))
    return [lec for lec in lectures if lec.pdf_rel]


def parse_tree(path: Path) -> tuple[dict[str, Node], list[tuple[str, str, str]]]:
    nodes: dict[str, Node] = {}
    related: list[tuple[str, str, str]] = []
    part = None
    stack: list[tuple[int, str, str | None]] = []  # (indent, id, group)
    for line in _lines(path):
        if line.rstrip().endswith(":") and not line.startswith(" "):
            part, stack = line.strip()[:-1], []
            continue
        if part == "related":
            m = re.match(r"^\s*(\S+)\s*->\s*(\S+)\s*:\s*(.*)$", line)
            if m:
                related.append((m.group(1), m.group(2), m.group(3).strip()))
            continue
        indent = len(line) - len(line.lstrip())
        cols = COLS.split(line.strip())
        label, node_id = cols[0], cols[1]
        tag = cols[2].strip("[]") if len(cols) > 2 else None
        while stack and stack[-1][0] >= indent:
            stack.pop()
        parent = stack[-1][1] if stack else None
        if part == "tree":
            group = tag or (stack[-1][2] if stack else None)
            nodes[node_id] = Node(node_id, label, "tree", parent, group)
        else:  # concepts
            nodes[node_id] = Node(node_id, label, "concept" if parent else "group", parent, parent)
            group = None
        stack.append((indent, node_id, group))
    return nodes, related


def parse_methods(folder: Path) -> tuple[dict[str, dict[str, list[str]]], list[GoldLink]]:
    meta: dict[str, dict[str, list[str]]] = {}
    gold: list[GoldLink] = []
    for md in sorted(folder.glob("*.md")):
        box = md.stem
        text = md.read_text(encoding="utf-8")
        body = text
        if text.startswith("---"):
            front, _, body = text[3:].partition("\n---")
            meta[box] = {
                k.strip(): [v.strip() for v in val.split(",") if v.strip()]
                for k, _, val in (line.partition(":") for line in front.splitlines() if ":" in line)
                if k.strip() in {"setup", "task", "data", "uses"}
            }
        h2 = h3 = ""
        for para in re.split(r"\n(?=#{2,3} )|\n\s*\n", body):
            first = para.strip().split("\n", 1)[0]
            if first.startswith("### "):
                h3 = first[4:].strip()
            elif first.startswith("## "):
                h2, h3 = first[3:].strip(), ""
            heading = h3 if h2.lower().startswith("key points") else ""
            for label, t1, p1, t2, p2 in LINK.findall(para):
                target, page = t1 or t2, p1 or p2
                m = PAGE_RANGE.search(label)
                pages = set(range(int(m.group(1)), int(m.group(2)) + 1)) if m else ({int(page)} if page else set())
                if pages:
                    gold.append(GoldLink(box, target.strip(), pages, para.strip(), heading))
    return meta, gold


@cache
def load(wiki_dir: Path | None = None) -> Catalog:
    wiki = Path(wiki_dir or config.WIKI_DIR)
    if not (wiki / "tree.txt").exists():
        raise SystemExit(f"Wiki content not found at {wiki} (set WIKI_DIR to ML-resources/content)")
    nodes, related = parse_tree(wiki / "tree.txt")
    meta, gold = parse_methods(wiki / "methods")
    sources = tomllib.loads(config.SOURCES_FILE.read_text()) if config.SOURCES_FILE.exists() else {}
    glossary = parse_glossary(wiki / "methods" / "glossary.md")
    return Catalog(parse_courses(wiki / "courses.txt"), parse_lectures(wiki / "lectures.txt"), nodes, related, meta, gold,
                   sources, glossary)


GLOSSARY_LINE = re.compile(r"^- \*\*(.+?)\*\*(?: \(also ([^)]*)\))? — (.+)$")  # as GLOSSARY_RE in the wiki's build.ts


def parse_glossary(path: Path) -> list[GlossaryTerm]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if m := GLOSSARY_LINE.match(line):
            aliases = [a.strip() for a in (m.group(2) or "").split(",") if a.strip()]
            out.append(GlossaryTerm(m.group(1).strip(), aliases, m.group(3).strip()))
    return out


def term_key(name: str) -> str:
    """Normalized term name for matching: lower case, only letters / digits, simple plural stripped."""
    key = re.sub(r"[^a-z0-9]+", " ", name.lower()).strip()
    return re.sub(r"(?<=[a-z]{3})s\b", "", key)


# ---------- exercise / reading discovery ----------

_SOLUTION = re.compile(r"solutions?|soln|answers?|l(?:ö|oe)sung(?:en)?|with_solution", re.I)


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def _tokens(rel: str) -> set[str]:
    stem = Path(rel).stem
    words = re.findall(r"[a-z]+|\d+", _SOLUTION.sub(" ", stem.lower()))
    return {w for w in words if w not in {"exercise", "exam", "sheet", "a", "b", "the", "with"}} | set(
        re.findall(r"\d+", stem))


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
        candidates = [p for p in problems if p not in paired and digits(p) <= digits(sol) and _tokens(p) & ts]
        best = max(candidates, key=lambda p: len(_tokens(p) & ts) / len(_tokens(p) | ts), default=None)
        if best:
            paired[best] = sol
        else:
            alone.append(sol)
    return sorted([(p, paired.get(p)) for p in problems] + [(s, None) for s in alone])


def discover(course: str, kind: str, globs: list[str], folder: Path) -> list[Document]:
    files = sorted({str(p.relative_to(folder)) for g in globs for p in folder.glob(g) if p.suffix.lower() == ".pdf"})
    return documents_from_files(course, kind, files)


def documents_from_files(course: str, kind: str, files: list[str]) -> list[Document]:
    """Exercise / reading documents from file paths (exercises paired with their solutions)."""
    pairs = pair_solutions(files) if kind == "exercise" else [(f, None) for f in files]
    return [Document(course, slug(Path(f).stem), Path(f).stem.replace("_", " "), f, [], kind=kind, solution_rel=sol)
            for f, sol in pairs]


# ---------- documents from the queue bucket ----------

KIND_DIRS = {"lecture": "lecture", "lectures": "lecture", "exercise": "exercise", "exercises": "exercise",
             "reading": "reading", "readings": "reading"}


def parse_key(key: str) -> tuple[str, str, str] | None:
    """'{course}/{lecture|exercise|reading}/{path}.pdf' -> (course dir, kind, path); None if the key doesn't fit."""
    parts = key.split("/")
    if len(parts) < 3 or not key.lower().endswith(".pdf") or parts[1].lower() not in KIND_DIRS:
        return None
    return parts[0], KIND_DIRS[parts[1].lower()], "/".join(parts[2:])


def resolve_course(cat: "Catalog", name: str) -> Course:
    """Course for a bucket folder: wiki course id, folder or title; otherwise a new course named after the folder."""
    for c in cat.courses.values():
        if name.lower() in (c.id.lower(), c.folder.lower(), c.title.lower()):
            return c
    course = Course(slug(name), name, name)
    cat.courses.setdefault(course.id, course)
    return cat.courses[course.id]


def documents_from_keys(cat: "Catalog", keys: list[str]) -> list[Document]:
    """Documents for bucket keys. Lectures are matched to the wiki by file name (sections, number, wiki path);
    exercises / reading get the wiki path when the wiki links the same file name. raw_key = the bucket key."""
    groups: dict[tuple[str, str], list[str]] = {}
    for key in keys:
        if parsed := parse_key(key):
            groups.setdefault(parsed[:2], []).append(parsed[2])
    out: list[Document] = []
    for (course_dir, kind), files in sorted(groups.items()):
        course = resolve_course(cat, course_dir)
        wiki_paths = {Path(lec.pdf_rel).name.lower(): lec.pdf_rel for lec in cat.lectures if lec.course == course.id}
        prefix = course.folder + "/"
        wiki_paths |= {Path(g.path).name.lower(): g.path[len(prefix):] for g in cat.gold if g.path.startswith(prefix)}

        def rel(file: str) -> str:  # path relative to the course folder, as the wiki's slide links use it
            return wiki_paths.get(Path(file).name.lower(), f"{kind}/{file}")

        def key(file: str) -> str:
            return f"{course_dir}/{kind}/{file}"

        if kind == "lecture":
            by_name = {Path(lec.pdf_rel).name.lower(): lec for lec in cat.lectures if lec.course == course.id}
            for f in sorted(files):
                wiki = by_name.get(Path(f).name.lower())
                if wiki:
                    out.append(Document(wiki.course, wiki.no, wiki.title, wiki.pdf_rel, wiki.sections, wiki.box_ids,
                                        raw_key=key(f)))
                else:
                    out.append(Document(course.id, slug(Path(f).stem), Path(f).stem.replace("_", " "), rel(f), [],
                                        raw_key=key(f)))
        else:
            for d in documents_from_files(course.id, kind, files):
                d.raw_key, d.solution_raw_key = key(d.pdf_rel), key(d.solution_rel) if d.solution_rel else None
                d.pdf_rel = rel(d.pdf_rel)
                d.solution_rel = rel(d.solution_rel) if d.solution_rel else None
                out.append(d)
    return out


_SKIP_TITLES = re.compile(
    r"^(cover|title page|copyright|preface|foreword|vorwort.*|acknowledg.*|(table of )?contents|inhalt(sverzeichnis)?|"
    r"mathematical notation|index|sachverzeichnis|stichwortverzeichnis|bibliography|references|literatur(verzeichnis)?)$",
    re.I,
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


def with_ranges(lecture: Lecture, pages: int, skip: set[int] | None = None) -> list[Section]:
    """Sections with end pages; skip-pages removed. A lecture without sections becomes one section."""
    skip = skip or set()
    raw = lecture.sections or [Section(1, lecture.title, 1)]
    out = []
    for i, sec in enumerate(raw):
        end = (raw[i + 1].start - 1) if i + 1 < len(raw) else pages
        kept = [p for p in range(sec.start, min(end, pages) + 1) if p not in skip]
        if kept:
            out.append(Section(sec.index, sec.title, kept[0], kept[-1]))
    return out


def section_boxes(cat: "Catalog", pdf_path: str, start: int, end: int) -> list[tuple[str, str, list[str]]]:
    """Wiki boxes whose key-point slide links overlap these pages: [(id, label, key-point headings)], ordered by the
    first linked page. The headings are the wiki's own topic names (e.g. "Weighted kNN", "Choosing k")."""
    pages = set(range(start, end + 1))
    first: dict[str, int] = {}
    heads: dict[str, dict[str, int]] = {}
    for g in cat.gold:
        if g.path != pdf_path or g.box_id not in cat.nodes or not g.pages & pages:
            continue
        p = min(g.pages & pages)
        first[g.box_id] = min(first.get(g.box_id, p), p)
        if g.heading:
            h = heads.setdefault(g.box_id, {})
            h[g.heading] = min(h.get(g.heading, p), p)
    return [(b, cat.nodes[b].label, sorted(heads.get(b, {}), key=heads.get(b, {}).get)) for b in sorted(first, key=first.get)]


def slide_link(course: Course, doc: Document, start: int, end: int) -> str:
    """Wiki link format: [ML 2.1, S. 4–8](<Maschinelles Lernen (TUM)/Lectures/2.1_kNN.pdf#page=4>)"""
    pages = f"S. {start}" if start == end else f"S. {start}–{end}"
    name = doc.no if doc.kind == "lecture" else doc.title
    return f"[{course.label} {name}, {pages}](<{course.folder}/{doc.pdf_rel}#page={start}>)"
