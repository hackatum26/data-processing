"""(2) Summary DB: PDFs from the Raw DB -> detailed Markdown summaries in MongoDB (Gemini via LangChain).

Gemini reads the PDF itself (text, formulas and figures), so no text extraction is needed.
"""

from datetime import UTC, datetime
from pathlib import PurePosixPath

from langchain_core.messages import HumanMessage, SystemMessage
from pymongo import MongoClient

from . import config, llm, raw

SYSTEM = """You write detailed lecture notes in Markdown for a university wiki.
Summarize the attached lecture slides. Rules:
- Keep every definition, formula, algorithm step, assumption and result. Write formulas in LaTeX ($...$ / $$...$$).
- Describe figures and plots when they carry information (e.g. decision boundaries, loss curves).
- Be scientifically precise; do not simplify technical content and do not add facts that are not on the slides.
- Drop only repetition, slide numbers, logos and administrative remarks.
- Write in English, even if the slides are in another language.
- Use ## and ### headings for the topics. Do not add an introduction or a closing remark."""


def summarize_pdf(data: bytes, title: str) -> str:
    file = llm.upload_pdf(data, title)
    try:
        message = HumanMessage(
            content=[
                {"type": "text", "text": f"Lecture: {title}"},
                {"type": "file", "file_id": file.uri, "mime_type": "application/pdf"},
            ]
        )
        return llm.chat_model().with_retry(**llm.RETRY).invoke([SystemMessage(SYSTEM), message]).text
    finally:
        llm.delete_file(file)


def run(force: bool = False) -> None:
    summaries = MongoClient(config.MONGO_URI)[config.MONGO_DB]["summaries"]
    for key in raw.list_keys():
        if not force and summaries.count_documents({"_id": key}, limit=1):
            print(f"  skip {key} (already summarized)")
            continue
        title = PurePosixPath(key).stem
        print(f"  summarizing {key}")
        markdown = summarize_pdf(raw.get(key), title)
        summaries.replace_one(
            {"_id": key},
            {
                "_id": key,
                "title": title,
                "markdown": f"# {title}\n\n{markdown}",
                "source": f"s3://{config.S3_BUCKET}/{key}",
                "model": config.GEMINI_MODEL,
                "created_at": datetime.now(UTC),
            },
            upsert=True,
        )
        print(f"  saved summary for {key}")
