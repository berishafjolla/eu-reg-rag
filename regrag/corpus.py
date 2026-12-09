"""Download EU regulations from the Publications Office and split them into citable passages."""
import json
import re
import urllib.request
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path

from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

# CELEX number -> short name used in citations
LAWS = {
    "32016R0679": "GDPR",
    "32024R1689": "AI Act",
    "32022R2554": "DORA",
    "32013R0231": "AIFMD Delegated Regulation",
}
SOURCE = "http://publications.europa.eu/resource/celex/{}"
MAX_WORDS = 200      # target passage length, below the embedding model's 512-token limit
MAX_LEAD_WORDS = 60  # a lead-in sentence this short is repeated in every part of a split paragraph
MARKER = re.compile(r"^(\([a-z0-9]+\)|\d+\.|[–—-])$", re.I)


@dataclass(frozen=True)
class Passage:
    id: str         # e.g. "32022R2554/5/2/0": law / article / paragraph / part
    law: str
    article: str
    paragraph: str  # "" when the article has no numbered paragraphs
    title: str
    text: str

    @property
    def citation(self) -> str:
        para = f"({self.paragraph})" if self.paragraph else ""
        return f"{self.law}, Article {self.article}{para}"

    @property
    def search_text(self) -> str:
        """Text used for retrieval: the law and article title give a short passage its context."""
        return f"{self.law} Article {self.article} {self.title}. {self.text}"


def clean(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("\u00a0", " ")).strip()


def blocks(node) -> list[str]:
    """Leaf paragraphs in reading order, with list markers such as "(a)" joined to their text."""
    out, marker = [], ""
    for p in node.select("p.oj-normal"):
        text = clean(p.get_text())
        if not text:
            continue
        if MARKER.match(text):
            marker = f"{marker} {text}".strip()
            continue
        out.append(f"{marker} {text}".strip())
        marker = ""
    return out


def pack(parts: list[str], max_words: int = MAX_WORDS) -> list[str]:
    """Join blocks into passages of about max_words, never cutting inside a block."""
    if not parts:
        return []
    lead = parts[0] if len(parts) > 1 and len(parts[0].split()) <= MAX_LEAD_WORDS else ""
    packed, current = [], [parts[0]]
    for part in parts[1:]:
        if sum(len(c.split()) for c in current) + len(part.split()) > max_words:
            packed.append(" ".join(current))
            current = [lead] if lead else []
        current.append(part)
    packed.append(" ".join(current))
    return packed


def parse(celex: str, html: str) -> list[Passage]:
    soup = BeautifulSoup(html, "lxml")
    passages = []
    for art in soup.find_all("div", class_="eli-subdivision", id=re.compile(r"^art_\d+[a-z]*$")):
        number = art["id"][4:]
        heading = art.find("p", class_="oj-sti-art")
        title = clean(heading.get_text()) if heading else ""
        paragraphs = art.find_all("div", id=re.compile(r"^\d{3}\.\d{3}$"), recursive=False)
        sections = [(str(int(d["id"].split(".")[1])), d) for d in paragraphs] or [("", art)]
        for para, node in sections:
            parts = blocks(node)
            if para and parts:  # the number is already in the citation
                parts[0] = re.sub(r"^\d+\.\s*", "", parts[0])
            for i, text in enumerate(pack(parts)):
                passages.append(
                    Passage(f"{celex}/{number}/{para or 0}/{i}", LAWS[celex], number, para, title, text)
                )
    return passages


def download(celex: str, folder: Path) -> str:
    path = folder / f"{celex}.xhtml"
    if not path.exists():
        request = urllib.request.Request(
            SOURCE.format(celex),
            headers={"Accept": "application/xhtml+xml", "Accept-Language": "eng", "User-Agent": "eu-reg-rag"},
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            path.write_bytes(response.read())
    return path.read_text(encoding="utf-8")


def build(folder: Path) -> list[Passage]:
    folder.mkdir(parents=True, exist_ok=True)
    passages = [p for celex in LAWS for p in parse(celex, download(celex, folder))]
    with open(folder / "passages.jsonl", "w", encoding="utf-8") as f:
        for p in passages:
            f.write(json.dumps(asdict(p), ensure_ascii=False) + "\n")
    return passages


def load(folder: Path) -> list[Passage]:
    with open(folder / "passages.jsonl", encoding="utf-8") as f:
        return [Passage(**json.loads(line)) for line in f]
