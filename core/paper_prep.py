"""Paper preprocessing: the input PDF is converted once to Markdown + figure images.

  python paper_prep.py PAPER.pdf OUT_DIR

The conversion runs MinerU 2.7.6 locally (backend vlm-auto-engine, no remote
service) and is cached by the SHA-256 of the PDF. The prepared directory holds:
  paper.md      section index, then the paper (equations in LaTeX, tables as
                HTML/Markdown, figures as image links with captions); the
                reference list is removed, the appendix is kept
  images/       figure images referenced by paper.md
  prep.json     PDF hash, converter version, conversion seconds, sizes
Every generation stage reads paper.md; nothing else sees the PDF.
"""

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

V2 = Path(__file__).resolve().parents[1]
MINERU = Path(os.environ.get("MINERU_BIN", V2 / "envs" / "mineru2" / "bin" / "mineru"))
CACHE = V2 / "papers_md" / "cache"
READING_GUIDE = (
    "The paper is given as Markdown converted from the user's PDF: equations are LaTeX, tables are "
    "Markdown/HTML, and figures are image files referenced with their captions. It starts with a section "
    "index giving the line where each section begins. The target is only the main algorithm the paper "
    "proposes. Determine it from the method section and the algorithm box(es); the appendix may contain "
    "implementation details of that algorithm, so consult it where the method points to it. Figures only "
    "help understanding: when a figure disagrees with the text or an algorithm box, follow the text."
)

HEADING = re.compile(r"^(#{1,6})\s+(.*)$")
REFERENCES = re.compile(r"^#{1,6}\s*(references|bibliography)\s*$", re.I)
APPENDIX_AFTER_REFS = re.compile(r"^#{1,6}\s*([A-Z](\.\d+)*\.?\s|appendix|supplementary)|appendix", re.I)  # also "A. Appendix: ..."


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def convert(pdf, work):
    # default locations unless set in the environment (MINERU_BIN, MINERU_HOME, HF_HOME, HF_HUB_CACHE, CUDA_HOME)
    home = Path(os.environ.get("MINERU_HOME", V2 / "home_sandbox"))
    home.mkdir(parents=True, exist_ok=True)
    hf_home = os.environ.get("HF_HOME", str(Path.home() / ".cache" / "huggingface"))
    env = dict(os.environ, HOME=str(home), HF_HOME=hf_home, HF_HUB_CACHE=os.environ.get("HF_HUB_CACHE", hf_home + "/hub"),
               MINERU_MODEL_SOURCE=os.environ.get("MINERU_MODEL_SOURCE", "huggingface"))
    cuda = V2 / "envs" / "mineru2" / "lib" / "python3.12" / "site-packages" / "nvidia" / "cu13"
    if "CUDA_HOME" not in os.environ and cuda.exists():
        env["CUDA_HOME"] = str(cuda)
    # MINERU_EXTRA_ARGS: extra engine arguments, e.g. "--gpu-memory-utilization 0.2" on a shared GPU
    # (MinerU's default takes half of the GPU); the conversion output does not depend on it
    extra = os.environ.get("MINERU_EXTRA_ARGS", "").split()
    subprocess.run([str(MINERU), "-p", str(pdf), "-o", str(work), "-b", "vlm-auto-engine", "-l", "en", *extra],
                   check=True, env=env, capture_output=True, text=True)
    stem = Path(pdf).stem
    out = work / stem / "vlm"
    return out / f"{stem}.md", out / "images"


def drop_references(lines):
    """Remove the reference list; keep any appendix that follows it."""
    out, skipping = [], False
    for line in lines:
        if REFERENCES.match(line.strip()):
            skipping = True
            continue
        if skipping and HEADING.match(line.strip()) and APPENDIX_AFTER_REFS.match(line.strip()):
            skipping = False
        if not skipping:
            out.append(line)
    return out


def index(lines, offset):
    entries = []
    for i, line in enumerate(lines, 1):
        m = HEADING.match(line.strip())
        if m:
            entries.append(f"- line {i + offset}: {m.group(2).strip()}")
    return entries


def prepare(pdf, out_dir):
    pdf, out_dir = Path(pdf).resolve(), Path(out_dir).resolve()
    digest = sha256(pdf)
    cached = CACHE / digest
    t0 = time.time()
    if not (cached / "paper_raw.md").exists():
        work = cached / "work"
        work.mkdir(parents=True, exist_ok=True)
        md, images = convert(pdf, work)
        shutil.copy(md, cached / "paper_raw.md")
        if images.exists():
            shutil.copytree(images, cached / "images", dirs_exist_ok=True)
        (cached / "seconds.txt").write_text(f"{time.time() - t0:.1f}")
    body = drop_references((cached / "paper_raw.md").read_text().splitlines())
    guide = ["# Reading guide", "", READING_GUIDE, "", "# Section index", ""]
    first = index(body, 0)
    head_len = len(guide) + len(first) + 2
    toc = index(body, head_len)
    text = "\n".join(guide + toc + ["", "---"] + body) + "\n"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "paper.md").write_text(text)
    if (cached / "images").exists():
        shutil.copytree(cached / "images", out_dir / "images", dirs_exist_ok=True)
    info = {"pdf": str(pdf), "sha256": digest, "converter": "MinerU 2.7.6 vlm-auto-engine (local)",
            "conversion_seconds": float((cached / "seconds.txt").read_text()), "paper_md_chars": len(text),
            "images": len(list((out_dir / "images").glob("*"))) if (out_dir / "images").exists() else 0}
    (out_dir / "prep.json").write_text(json.dumps(info, indent=1))
    return out_dir / "paper.md", info


if __name__ == "__main__":
    print(json.dumps(prepare(sys.argv[1], sys.argv[2])[1], indent=1))
