"""Download two public Thai-English test sets and convert them to dataset releases.

    uv run --extra hub python benchmarks/public/prepare.py --out data/public

Writes, under the output folder:

- ``tvspeech300``: 300 clips of TVSpeech (typhoon-ai/TVSpeech, CC BY 4.0),
  real speech from Thai YouTube channels: every clip whose transcript
  contains Latin letters, plus Thai-only clips drawn at random (seed 0) to
  make 300, in the ``test`` split;
- ``csfleurs``: the Thai-English clips of CS-FLEURS (byan/cs-fleurs,
  CC BY-NC 4.0), synthetic code-switched speech from MMS text-to-speech.
  The dataset format allows synthetic speech only in the ``train`` split
  (ADR 0006), so it is written there and evaluated with ``--split train``.

Transcripts are brought in line with docs/transcription-guidelines.md where
the scorer would treat them differently anyway: noise tags and hesitation
sounds are left out, brackets and PAIYANNOI are removed, dots leave Thai
abbreviations and ``&`` is written as the word. Clips whose transcript
still breaks a convention (a time with a colon, a symbol read aloud) are
left out and listed. Speaker IDs are hashes of the source IDs.

Downloads go to ``<out>/raw``; nothing is uploaded.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import shutil
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from thai_codeswitch_asr.conventions import find_convention_problems
from thai_codeswitch_asr.manifest import validate_dataset

TVSPEECH = ("typhoon-ai/TVSpeech", "data/test-00000-of-00001.parquet")
CSFLEURS = ("byan/cs-fleurs", "mms/test")
SUBSET_SIZE = 300

HESITATION = re.compile(
    r"(?<!\S)(?:เอ่อ|อืม|เอิ่ม|อ่า)(?!\S)|\b(?:uh+|um+|uhm|erm|hmm+|mm+)\b",
    re.IGNORECASE,
)
TAG = re.compile(r"\[(?:ns|noise|music|laugh|sil|unk)\]", re.IGNORECASE)
THAI_ABBREVIATION = re.compile(r"(?<![ก-๎])[ก-ฮ]{1,2}\.(?:[ก-ฮ]{1,2}\.?)*")


def speaker_id(source: str) -> str:
    """Return a speaker ID that does not reveal the source ID."""
    return "spk_" + hashlib.sha256(source.encode()).hexdigest()[:12]


def fix_conventions(text: str) -> str:
    """Bring a third-party transcript in line with the project's conventions."""
    text = TAG.sub(" ", text)
    text = HESITATION.sub(" ", text)
    text = re.sub(r"[\[\](){}<>\"]", " ", text)
    text = text.replace("ฯลฯ", "และอื่น ๆ").replace("ฯ", "")
    text = THAI_ABBREVIATION.sub(lambda match: match.group(0).replace(".", ""), text)
    text = re.sub(r"\s*&\s*", " and ", text)
    return re.sub(r"\s+", " ", text).strip()


def write_release(root: Path, rows: list[dict[str, Any]]) -> None:
    """Write manifest.jsonl and speakers.jsonl, then validate the release."""
    lines = [json.dumps(row, ensure_ascii=False) + "\n" for row in rows]
    (root / "manifest.jsonl").write_text("".join(lines), encoding="utf-8", newline="\n")
    speakers = sorted({row["speaker_id"] for row in rows})
    speaker_lines = [json.dumps({"speaker_id": spk}) + "\n" for spk in speakers]
    (root / "speakers.jsonl").write_text("".join(speaker_lines), encoding="utf-8", newline="\n")
    issues = validate_dataset(root / "manifest.jsonl", root / "speakers.jsonl").issues
    print(f"{root.name}: {len(rows)} clips, {len(speakers)} speakers, {len(issues)} issues")
    for issue in list(issues)[:10]:
        print(f"  {issue}")


def report_dropped(name: str, dropped: Iterable[tuple[str, list[str]]]) -> None:
    dropped = list(dropped)
    print(f"{name}: left out {len(dropped)} clips whose transcript breaks a convention")
    for clip, problems in dropped:
        print(f"  {clip}: {', '.join(problems)}")


def tvspeech(raw: Path, out: Path) -> None:
    import pyarrow.parquet as pq  # from the 'hub' extra
    from huggingface_hub import hf_hub_download

    repo, filename = TVSPEECH
    parquet = hf_hub_download(repo, filename, repo_type="dataset", local_dir=raw / "tvspeech")
    rows: list[dict[str, Any]] = []
    audio: dict[str, bytes] = {}
    dropped: list[tuple[str, list[str]]] = []
    for record in pq.read_table(parquet).to_pylist():
        clip = "tv_" + re.sub(r"[^a-z0-9_-]", "-", record["audio_id"].lower())[:60]
        text = fix_conventions(record["sentence"])
        problems = find_convention_problems(text)
        if problems:
            dropped.append((clip, [f"{p.kind} {p.text!r}" for p in problems]))
            continue
        audio[clip] = record["audio"]["bytes"]
        rows.append(
            {
                "id": clip,
                "audio": f"audio/{clip}.wav",
                "text": text,
                # One speaker per source video: the first part of the ID.
                "speaker_id": speaker_id("tvspeech/" + record["audio_id"].split("_")[0]),
                "split": "test",
                "source": "spontaneous",
            }
        )
    report_dropped("tvspeech", dropped)

    english = [row for row in rows if re.search("[A-Za-z]", row["text"])]
    thai = [row for row in rows if not re.search("[A-Za-z]", row["text"])]
    picked = english + random.Random(0).sample(thai, SUBSET_SIZE - len(english))
    picked.sort(key=lambda row: row["id"])
    root = out / "tvspeech300"
    (root / "audio").mkdir(parents=True, exist_ok=True)
    for row in picked:
        (root / row["audio"]).write_bytes(audio[row["id"]])
    print(f"tvspeech300: {len(english)} clips with English, {len(picked) - len(english)} Thai-only")
    write_release(root, picked)


def csfleurs(raw: Path, out: Path) -> None:
    from huggingface_hub import hf_hub_download  # from the 'hub' extra

    repo, folder = CSFLEURS
    metadata = Path(
        hf_hub_download(
            repo, f"{folder}/metadata.jsonl", repo_type="dataset", local_dir=raw / "csfleurs"
        )
    )
    records = [json.loads(line) for line in metadata.read_text(encoding="utf-8").splitlines()]
    records = [record for record in records if record["language"] == "tha-eng"]

    def fetch(record: dict[str, Any]) -> Path:
        name = f"{folder}/{record['file_name']}"
        return Path(hf_hub_download(repo, name, repo_type="dataset", local_dir=raw / "csfleurs"))

    with ThreadPoolExecutor(8) as pool:
        files = list(pool.map(fetch, records))

    root = out / "csfleurs"
    (root / "audio").mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    dropped: list[tuple[str, list[str]]] = []
    for record, path in zip(records, files, strict=True):
        clip = "csf_" + record["id"].split(".")[-1].zfill(4)
        # Brackets in the generated text mark edits of the source sentence,
        # as in "[w]hile": keep their letters.
        text = fix_conventions(record["text"].replace("[", "").replace("]", ""))
        problems = find_convention_problems(text)
        if problems:
            dropped.append((clip, [f"{p.kind} {p.text!r}" for p in problems]))
            continue
        shutil.copyfile(path, root / "audio" / f"{clip}.wav")
        rows.append(
            {
                "id": clip,
                "audio": f"audio/{clip}.wav",
                "text": text,
                "speaker_id": speaker_id("csfleurs/" + record["speaker"]),
                "split": "train",
                "source": "synthetic",
                "duration_seconds": record["duration"],
            }
        )
    report_dropped("csfleurs", dropped)
    write_release(root, rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("data/public"), help="output folder")
    args = parser.parse_args()
    raw = args.out / "raw"
    tvspeech(raw, args.out)
    csfleurs(raw, args.out)


if __name__ == "__main__":
    main()
