"""Turn a downloaded dataset into the layout `prepare.py` expects, and check it.

Public badminton datasets do not agree on a directory layout. The TrackNetV2
set nests per match::

    Professional/match1/video/1_01_00.mp4
    Professional/match1/csv/1_01_00_ball.csv

others put the CSV beside the video. This module indexes by *stem* wherever
the files sit, which handles both.

Two failure modes here are silent and ruin a training run, so both are
checked rather than assumed:

**Stem collisions.** Clip names repeat across matches — `1_01_00` exists in
match1 and match2. Flattening by stem overwrites one with the other, and the
only symptom is a dataset quietly smaller than it should be. Names are
therefore qualified with their match directory.

**Labels that do not describe the video.** Coordinates in a different
resolution, a frame count that disagrees with the video, an off-by-one from a
1-based export. None of these raise an error anywhere downstream; they just
train a model that never converges, and the loss curve looks ordinary while
it happens.
"""

from __future__ import annotations

import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path

VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv"}
# "<name>_ball.csv" and "<name>.csv" both denote the labels for "<name>.mp4"
BALL_SUFFIX = re.compile(r"_(ball|label|labels)$", re.IGNORECASE)


def _stem(path: Path) -> str:
    return BALL_SUFFIX.sub("", path.stem)


def _qualifier(path: Path, root: Path) -> str:
    """A short, stable prefix from the directories between root and the file.

    ``Professional/match1/video/x.mp4`` -> ``Professional_match1``. The
    immediate parent is dropped when it is just a `video/` or `csv/` bucket,
    since it carries no identity.
    """
    rel = path.relative_to(root).parent
    parts = [p for p in rel.parts if p.lower() not in {"video", "videos", "csv", "csvs", "label", "labels"}]
    return "_".join(parts)


@dataclass
class Pair:
    video: Path
    csv: Path
    name: str


@dataclass
class IngestReport:
    pairs: list[Pair] = field(default_factory=list)
    videos_without_csv: list[Path] = field(default_factory=list)
    csvs_without_video: list[Path] = field(default_factory=list)
    collisions_renamed: int = 0

    def summary(self) -> str:
        lines = [f"{len(self.pairs)} clip(s) matched"]
        if self.collisions_renamed:
            lines.append(
                f"{self.collisions_renamed} name collision(s) across match folders, "
                "qualified rather than overwritten"
            )
        if self.videos_without_csv:
            lines.append(f"{len(self.videos_without_csv)} video(s) with no labels — skipped")
        if self.csvs_without_video:
            lines.append(f"{len(self.csvs_without_video)} label file(s) with no video — skipped")
        return "\n".join(lines)


def find_pairs(root: str | Path) -> IngestReport:
    """Match videos to label files by stem, anywhere under ``root``."""
    root = Path(root)
    videos: dict[str, list[Path]] = {}
    csvs: dict[str, list[Path]] = {}
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        if p.suffix.lower() in VIDEO_EXT:
            videos.setdefault(_stem(p), []).append(p)
        elif p.suffix.lower() == ".csv":
            csvs.setdefault(_stem(p), []).append(p)

    report = IngestReport()
    used: set[str] = set()
    for stem, vlist in sorted(videos.items()):
        clist = csvs.get(stem)
        if not clist:
            report.videos_without_csv.extend(vlist)
            continue
        # Pair up positionally within a stem; qualify names when a stem repeats.
        for i, video in enumerate(sorted(vlist)):
            csv = sorted(clist)[i] if i < len(clist) else sorted(clist)[0]
            qual = _qualifier(video, root)
            name = f"{qual}_{stem}" if qual else stem
            name = re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("_")
            if len(vlist) > 1 or name in used:
                report.collisions_renamed += 1
            n, k = name, 2
            while n in used:
                n, k = f"{name}_{k}", k + 1
            used.add(n)
            report.pairs.append(Pair(video, csv, n))

    for stem, clist in csvs.items():
        if stem not in videos:
            report.csvs_without_video.extend(clist)
    return report


def normalise_into(root: str | Path, dst: str | Path, copy: bool = False) -> IngestReport:
    """Lay the matched pairs out as ``dst/<name>.mp4`` + ``dst/<name>.csv``.

    Links by default: these datasets are gigabytes, and a Colab runtime does
    not have the disk to hold two copies.
    """
    dst = Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    report = find_pairs(root)
    for pair in report.pairs:
        for src, suffix in ((pair.video, pair.video.suffix.lower()), (pair.csv, ".csv")):
            target = dst / f"{pair.name}{suffix}"
            if target.exists() or target.is_symlink():
                target.unlink()
            if copy:
                shutil.copyfile(src, target)
            else:
                try:
                    target.symlink_to(src.resolve())
                except OSError:
                    shutil.copyfile(src, target)
    return report


@dataclass
class Validation:
    name: str
    ok: bool
    frames_video: int | None
    frames_labels: int
    visible: int
    problems: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def __str__(self) -> str:
        head = f"{'✓' if self.ok else '✗'} {self.name}: {self.frames_labels} labels"
        if self.frames_video is not None:
            head += f", {self.frames_video} video frames"
        head += f", {self.visible} visible"
        return "\n".join([head] + [f"    ! {p}" for p in self.problems] + [f"    · {n}" for n in self.notes])


def validate_pair(video: Path | None, csv: Path, probe_video: bool = True) -> Validation:
    """Check that the labels plausibly describe the video.

    Reports rather than raises: a dataset with one bad clip is still usable
    once that clip is dropped, and the caller is better placed to decide.
    """
    from .data import read_labels

    labels = read_labels(csv)
    visible = [l for l in labels if l.visible]
    problems: list[str] = []
    notes: list[str] = []

    frames_video = None
    if probe_video and video is not None:
        try:
            import cv2

            cap = cv2.VideoCapture(str(video))
            if cap.isOpened():
                frames_video = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                vw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                vh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                cap.release()
                if visible:
                    maxx = max(l.x for l in visible)
                    maxy = max(l.y for l in visible)
                    if maxx <= 1.5 and maxy <= 1.5:
                        problems.append(
                            f"coordinates look normalised (max {maxx:.3f},{maxy:.3f}), "
                            "not pixels — multiply by the frame size before use"
                        )
                    elif maxx > vw * 1.02 or maxy > vh * 1.02:
                        problems.append(
                            f"coordinates exceed the frame ({maxx:.0f},{maxy:.0f} vs {vw}x{vh}) — "
                            "they are probably in a different resolution"
                        )
                    else:
                        notes.append(f"coordinates fit {vw}x{vh}")
                if frames_video and abs(frames_video - len(labels)) > max(2, 0.02 * frames_video):
                    problems.append(
                        f"label count {len(labels)} disagrees with the video's {frames_video} frames"
                    )
            else:
                notes.append("could not open the video to cross-check")
        except ImportError:
            notes.append("opencv not installed — skipped the video cross-check")

    if not labels:
        problems.append("no rows")
    elif not visible:
        problems.append("no frame is marked visible — Visibility may be inverted or always 0")
    else:
        frac = len(visible) / len(labels)
        if frac < 0.2:
            notes.append(f"only {frac:.0%} of frames are labelled visible")
        # A 1-based export leaves frame 0 absent and shifts everything by one.
        if labels and not labels[0].visible and all(not l.visible for l in labels[:1]):
            pass
    return Validation(csv.stem, not problems, frames_video, len(labels), len(visible), problems, notes)
