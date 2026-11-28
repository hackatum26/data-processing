"""python -m pipeline [upload|summarize|conceptualize|all] [--force]"""

import argparse

from . import conceptualize, raw, summarize

parser = argparse.ArgumentParser(prog="pipeline")
parser.add_argument("stage", nargs="?", default="all", choices=["upload", "summarize", "conceptualize", "all"])
parser.add_argument("--force", action="store_true", help="redo lectures that were already summarized / conceptualized")
args = parser.parse_args()

if args.stage in ("upload", "all"):
    print("(1) Raw DB: uploading PDFs to Garage")
    raw.upload()
if args.stage in ("summarize", "all"):
    print("(2) Summary DB: summarizing into MongoDB")
    summarize.run(force=args.force)
if args.stage in ("conceptualize", "all"):
    print("(3) Graph DB: building concept graph in Neo4j")
    conceptualize.run(force=args.force)
