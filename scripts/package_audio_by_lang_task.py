"""Package audio + manifests per (language, task) for reproducibility.

Streams the JSONL manifests under manifests/{dataset}/{task}/ (never loading
fully), groups records by (spoken language, task), copies the referenced
audio, rewrites audio_filepath to package-relative paths, and emits one
reproducible .tar per group (sorted entries, fixed metadata, uncompressed —
audio is already compressed):

    packages/{lang}_{task}.tar
        audio/<path relative to the repo root>/...
        manifests/{split}_manifest.jsonl
        checksums.sha256

Run from the repo root:
    uv run python scripts/package_audio_by_lang_task.py
    uv run python scripts/package_audio_by_lang_task.py --dry-run
    uv run python scripts/package_audio_by_lang_task.py --lang azz --task asr
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tarfile
from dataclasses import dataclass, field
from pathlib import Path

import click
from rich import box
from rich.console import Console
from rich.table import Table
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
console = Console()


@dataclass
class Group:
    lang: str
    task: str
    dir: Path | None = None
    seen: set[Path] = field(default_factory=set)
    checksums: dict[str, str] = field(
        default_factory=dict
    )  # package-relative path -> sha256
    manifest_paths: dict[str, Path] = field(
        default_factory=dict
    )  # filename -> staged path
    manifest_owners: dict[str, str] = field(
        default_factory=dict
    )  # filename -> dataset that created it
    handles: dict[str, object] = field(default_factory=dict)  # filename -> open file
    entry_count: int = 0
    audio_count: int = 0
    audio_bytes: int = 0
    missing: list[str] = field(default_factory=list)
    bad: int = 0


def split_name(name: str) -> str:
    stem = Path(name).stem
    return stem[: -len("_manifest")] if stem.endswith("_manifest") else stem


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def iter_records(path: Path):
    """Stream JSONL records; fall back to a JSON array if the file is one."""
    with path.open("r", encoding="utf-8") as f:
        head = f.read(128)
        f.seek(0)
        if head.lstrip().startswith("["):
            yield from json.load(f)
            return
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                console.print(
                    f"[yellow]! {path}:{lineno}: skipping unparseable line[/yellow]",
                    highlight=False,
                )


def manifest_files(manifests_dir: Path) -> list[tuple[str, str, str, Path]]:
    """(dataset, task_dir, split, path) for each manifest file."""
    return [
        (p.parents[1].name, p.parent.name, split_name(p.name), p)
        for p in sorted(manifests_dir.glob("*/*/*_manifest.json*"))
        if p.is_file()
    ]


def make_reproducible_tar(src_dir: Path, tar_path: Path) -> None:
    """Deterministic tar: sorted walk, fixed owner/times, PAX format (long paths)."""
    with tarfile.open(tar_path, "w", format=tarfile.PAX_FORMAT) as tar:
        for dirpath, dirnames, filenames in os.walk(src_dir):
            dirnames.sort()
            dp = Path(dirpath)
            info = tar.gettarinfo(str(dp), arcname=dp.relative_to(src_dir).as_posix())
            info.uid = info.gid = 0
            info.uname = info.gname = ""
            info.mtime = 0
            tar.addfile(info)
            for name in sorted(filenames):
                fp = dp / name
                info = tar.gettarinfo(
                    str(fp), arcname=fp.relative_to(src_dir).as_posix()
                )
                info.uid = info.gid = 0
                info.uname = info.gname = ""
                info.mtime = 0
                with fp.open("rb") as fh:
                    tar.addfile(info, fh)


@click.command(help=__doc__)
@click.option(
    "--manifests-dir",
    type=click.Path(path_type=Path, exists=True, file_okay=False),
    default=ROOT / "manifests",
    show_default=True,
    help="Root of the dataset manifests (expects {dataset}/{task}/<split>_manifest.json).",
)
@click.option(
    "--out-dir",
    type=click.Path(path_type=Path),
    default=ROOT / "packages",
    show_default=True,
    help="Where staging dirs and the final .tar files are written.",
)
@click.option(
    "--lang", type=str, multiple=True, help="Only this language (repeatable)."
)
@click.option("--task", type=str, multiple=True, help="Only this task (repeatable).")
@click.option(
    "--dry-run", is_flag=True, help="Report groups without copying or tarring."
)
@click.option(
    "--keep-staging", is_flag=True, help="Keep unpacked staging dirs after tarring."
)
def main(manifests_dir, out_dir, lang, task, dry_run, keep_staging):
    files = manifest_files(manifests_dir)
    if not files:
        raise click.ClickException(
            f"no manifests found under {manifests_dir} (expected {{dataset}}/{{task}}/<split>_manifest.json)"
        )

    groups: dict[tuple[str, str], Group] = {}
    for dataset, task_dir, split, mpath in tqdm(files, desc="Manifests", unit="file"):
        if task and task_dir not in task:
            continue
        for rec in iter_records(mpath):
            # Group by the *spoken* language: AST rows carry source_lang=en
            # (Canary's prompt token), and the real language is in `lang`.
            rec_lang = str(
                rec.get("lang")
                or rec.get("source_lang")
                or rec.get("language")
                or dataset
            )
            rec_task = str(rec.get("task") or task_dir)
            if (lang and rec_lang not in lang) or (task and rec_task not in task):
                continue
            g = groups.setdefault((rec_lang, rec_task), Group(rec_lang, rec_task))
            if not dry_run and g.dir is None:
                g.dir = out_dir / f"{rec_lang}_{rec_task}"
                g.dir.mkdir(parents=True, exist_ok=True)
                (g.dir / "manifests").mkdir(exist_ok=True)

            key = rec.get("audio_filepath")
            if not key:
                g.bad += 1
                continue
            src = Path(key)
            if not src.is_absolute():
                src = ROOT / src
            try:
                rel = src.relative_to(ROOT)
            except ValueError:
                g.bad += 1
                console.print(
                    f"[yellow]! skipping {src}: outside {ROOT}[/yellow]",
                    highlight=False,
                )
                continue
            if src not in g.seen:
                if not src.is_file():
                    g.missing.append(str(src))
                    continue
                g.seen.add(src)
                if not dry_run:
                    dest = g.dir / "audio" / rel
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src, dest)
                    g.checksums[dest.relative_to(g.dir).as_posix()] = sha256_file(src)
                    g.audio_count += 1
                    g.audio_bytes += src.stat().st_size

            entry = dict(rec)
            entry["audio_filepath"] = f"audio/{rel.as_posix()}"
            fname = f"{split}_manifest.jsonl"
            if g.manifest_owners.get(fname) not in (None, dataset):
                # another dataset already owns the plain split name in this group
                fname = f"{dataset}_{split}_manifest.jsonl"
            if g.manifest_owners.get(fname) not in (None, dataset):
                g.bad += 1
                console.print(
                    f"[yellow]! duplicate manifest {fname} in group {rec_lang}/{rec_task}[/yellow]",
                    highlight=False,
                )
                continue
            if not dry_run:
                mpath_out = g.dir / "manifests" / fname
                if fname not in g.handles:
                    g.manifest_paths[fname] = mpath_out
                    g.manifest_owners[fname] = dataset
                    g.handles[fname] = mpath_out.open(
                        "a", encoding="utf-8", newline="\n"
                    )
                g.handles[fname].write(json.dumps(entry, ensure_ascii=False) + "\n")
            g.entry_count += 1

    if not groups:
        console.print("No records matched the given filters.")
        return

    if not dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)

    table = Table(box=box.SIMPLE, show_lines=False)
    table.add_column("lang")
    table.add_column("task")
    table.add_column("entries", justify="right")
    table.add_column("audio files", justify="right")
    table.add_column("audio size", justify="right")
    table.add_column("missing", justify="right")
    table.add_column("output", overflow="fold")
    for (rec_lang, rec_task), g in sorted(groups.items()):
        if dry_run:
            table.add_row(
                rec_lang,
                rec_task,
                str(g.entry_count),
                str(len(g.seen)),
                "-",
                str(len(g.missing)),
                "-",
            )
            continue
        for fh in g.handles.values():
            fh.close()
        for mpath_out in g.manifest_paths.values():
            g.checksums[mpath_out.relative_to(g.dir).as_posix()] = sha256_file(
                mpath_out
            )
        with (g.dir / "checksums.sha256").open("w", encoding="utf-8") as fh:
            for name in sorted(g.checksums):
                fh.write(f"{g.checksums[name]}  {name}\n")
        with console.status(
            f"Writing [bold]{out_dir / f'{rec_lang}_{rec_task}.tar'}[/bold]"
        ):
            tar_path = out_dir / f"{rec_lang}_{rec_task}.tar"
            make_reproducible_tar(g.dir, tar_path)
        if not keep_staging:
            shutil.rmtree(g.dir)
        table.add_row(
            rec_lang,
            rec_task,
            str(g.entry_count),
            str(g.audio_count),
            f"{g.audio_bytes / 2**30:.2f} GiB",
            str(len(g.missing)),
            str(tar_path),
        )
        for m in g.missing:
            console.print(f"[yellow]! missing audio: {m}[/yellow]", highlight=False)

    console.print(table)
    total_bad = sum(g.bad for g in groups.values())
    if total_bad:
        console.print(
            f"[yellow]{total_bad} record(s) skipped (bad audio path or manifest collision)[/yellow]"
        )
    if dry_run:
        console.print("[dim]dry run: nothing was copied or written[/dim]")


if __name__ == "__main__":
    main()
