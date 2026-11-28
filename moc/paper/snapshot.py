"""Write paper/source/doc.xml from saved reads of the Paper Draft doc.

A read of the whole doc is capped. The reply marks each cut with <gap cap='true' from=ID/>
(one inside a list or table if the cut falls there, and one at the top level) and names the
read that continues it in `next`; send that back as {"kind": "view", ...next} and repeat
with each `then` until a reply has no `next`. The cap moves when earlier text changes, so
take every id from the same round of reads. Save each reply (the tool writes large replies
to a file; a small one can be saved as its bare XML) and pass the files, the first read first:

    python snapshot.py HEAD.txt PART.xml TAIL.txt
"""
import json
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

CAPPED = re.compile(r"<gap [^>]*cap='true'[^>]*from='([^']+)'[^>]*/>")


def xml_of(path: str) -> str:
    text = Path(path).read_text().strip()
    if text.startswith("<doc"):
        return text
    reply = json.loads(json.loads(text)[1]["text"].split("\n", 1)[0])
    return reply.get("xml") or reply["data"]["xml"]


def content(part: str) -> tuple[str, str]:
    """(id of the first block, the blocks) of a continuation read, without its wrappers."""
    head = re.match(r"<doc ([^>]*)>", part)
    body = part[head.end():part.rindex("</doc>")]
    if "parent='" in head.group(1):            # a read inside a list or table: drop its shell
        body = body[body.index(">") + 1:body.rindex("<")]
    body = re.sub(r"^\s*<gap [^>]*/>", "", body)
    return re.match(r"<\w+ id='([^']+)'", body).group(1), body


def main() -> None:
    doc, *rest = [xml_of(p) for p in sys.argv[1:]]
    parts = dict(content(p) for p in rest)
    short = lambda i: i[i.rindex("."):]         # noqa: E731  ids are printed with or without the session
    parts = {short(k): v for k, v in parts.items()}
    while (gap := CAPPED.search(doc)):
        want = short(gap.group(1))
        assert want in parts, f"no part starts at {gap.group(1)}: read on from there"
        doc = doc[:gap.start()] + parts.pop(want) + doc[gap.end():]
    assert not parts, f"parts that join nowhere: {list(parts)}"
    doc = doc.replace("complete='false'", "complete='true'", 1)
    root = ET.fromstring(doc)
    out = Path(__file__).resolve().parent / "source" / "doc.xml"
    out.write_text(doc)
    print(f"written: {out} (rev {root.get('rev')}, {len(root)} blocks, "
          f"{len(root.findall('.//media'))} pictures, {len(root.findall('table'))} tables)")


if __name__ == "__main__":
    main()
