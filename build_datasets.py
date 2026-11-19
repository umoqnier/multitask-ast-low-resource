import os
from pathlib import Path

import click
from nemo.collections.asr.parts.utils.manifest_utils import write_manifest
from rich.console import Console
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    DownloadColumn,
    Progress,
    SpinnerColumn,
    TaskProgressColumn,
    TextColumn,
)
from rich.table import Table

from data.processors import (
    AN4Processor,
    MapugungunProcessor,
    NahuatlProcessor,
    QuechuaProcessor,
    normalize_entry,
)
from utils.configs import (
    AN4_PATH,
    DATASET_DOWNLOAD_REGISTRY,
    LANG_CODES,
    MAPUCHE_ID,
    NAHUATL_PATH,
    QUECHUA_PATH,
    SPLITS_RATIOS,
)
from utils.downloader import download_dataset
from utils.extraction import extract_dataset
from utils.logging_utils import get_logger, setup_logging

# Initialize Rich console and logger
console = Console()

PROCESSOR_MAP = {
    "azz": {
        "class": NahuatlProcessor,
        "name": "Nahuatl",
        "out_manifests_subdir": "nahuatl",
        "kwargs": {"data_dir": NAHUATL_PATH},
    },
    "map": {
        "class": MapugungunProcessor,
        "name": "Mapugungun",
        "out_manifests_subdir": "mapugungun",
        "kwargs": {"dataset_id": MAPUCHE_ID},
    },
    "que": {
        "class": QuechuaProcessor,
        "name": "Quechua",
        "out_manifests_subdir": "quechua",
        "kwargs": {"data_dir": QUECHUA_PATH, "split_mapping": {}},  # Add mapping here
    },
    "an4": {
        "class": AN4Processor,
        "name": "AN4",
        "out_manifests_subdir": "an4",
        "kwargs": {"data_dir": AN4_PATH},
    },
}


@click.command()
@click.option(
    "--out",
    "-o",
    default="manifests",
    type=click.Path(),
    help="Output directory for manifests and audio chunks.",
)
@click.option(
    "--task",
    "-t",
    type=click.Choice(["asr", "ast", "multitask"], case_sensitive=False),
    default="ast",
    help="Task type: 'asr' (transcriptions only), 'ast' (translations), or 'multitask'.",
)
@click.option(
    "--max-examples",
    "-m",
    type=int,
    default=None,
    help="Limit the number of examples per split for debugging. If not set, use the whole dataset.",
)
@click.option(
    "--language-mode",
    type=click.Choice(["map", "que", "azz", "an4", "multilang"]),
    default="azz",
    help="Language mode: 'azz' (Nahuatl), 'map (Mapudungun)', 'que (Quechua)', 'en' (AN4), or 'multilang' (all).",
)
@click.option(
    "--streaming", is_flag=True, help="Enable streaming for HF datasets (prototyping)."
)
@click.option(
    "--download",
    "-d",
    is_flag=True,
    help="Download the dataset from the registry before building manifests.",
)
def build(out, task, max_examples, language_mode, streaming, download):
    """
    Build datasets for Canary experiments.
    """
    out = Path(out)
    setup_logging(
        log_file=f"logs/build_dataset_{language_mode}_{task}.log",
    )
    logger = get_logger(__name__)
    title = (
        "Multilingual Dataset Builder"
        if language_mode == "multilang"
        else f"{PROCESSOR_MAP[language_mode]['name']} Dataset Builder"
    )

    console.print(
        Panel(
            f"[bold blue]{title}[/bold blue]\n[grey]Mode: {language_mode} | Task: {task} | Output: {out}",
            expand=False,
        )
    )
    try:
        # 1. Determine which processors to run
        selected_langs = (
            list(PROCESSOR_MAP.keys())
            if language_mode == "multilang"
            else [language_mode]
        )

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            DownloadColumn(),
            TaskProgressColumn(),
            console=console,
        ) as progress:
            # 0. Download and Extract datasets if flag is enabled
            # (downloader/extraction skip codes absent from the registry, e.g. HF-only 'map')
            if download:
                console.print("[bold blue]🌐 Downloading datasets...[/bold blue]")
                for lang_code in selected_langs:
                    download_dataset(lang_code, DATASET_DOWNLOAD_REGISTRY, progress)

                console.print("[bold blue]📦 Extracting datasets...[/bold blue]")
                for lang_code in selected_langs:
                    extract_dataset(lang_code, DATASET_DOWNLOAD_REGISTRY, progress)

                console.print(
                    "[bold green]✅ Dataset preparation complete![/bold green]\n"
                )
            else:
                console.print(
                    "[bold green]✅ Dataset doesn't need preparation[/bold green]\n"
                )

            for lang_code in selected_langs:
                config = PROCESSOR_MAP[lang_code]

                os.makedirs(out / Path(language_mode) / Path(task), exist_ok=True)
                manifest_paths = {
                    "train": out
                    / Path(language_mode)
                    / Path(task)
                    / Path("train_manifest.json"),
                    "validation": out
                    / Path(language_mode)
                    / Path(task)
                    / Path("val_manifest.json"),
                    "test": out
                    / Path(language_mode)
                    / Path(task)
                    / Path("test_manifest.json"),
                }

                processor_args = {
                    "name": config["name"],
                    "out_dir": Path(out) / Path(config["out_manifests_subdir"]),
                    # All processors accept it; passing it lets them stop early
                    # instead of building entries we only keep via the trim below.
                    "max_examples": max_examples,
                    **config["kwargs"],
                }

                # 2. Inject streaming flag only if the processor is Mapugungun (or supports streaming)
                if config["class"] == MapugungunProcessor:
                    processor_args["streaming"] = streaming

                console.print(f"[yellow]⚙️ Processing {config['name']}...[/yellow]")
                logger.info(f"Processor args = {processor_args}")
                processor = config["class"](**processor_args)

                progress_task = progress.add_task(
                    description=f"Building {config['name']}...", total=None
                )
                lang_entries = processor.process(task=task)

                # Proportional safety-net trim if max_examples is set.
                # (Mapudungun allocates its budget inside the processor using the
                # real HF split sizes, so don't trim it a second time; Nahuatl
                # already self-caps to these exact limits and stops cutting audio
                # early, so the trim is a no-op there.)
                if max_examples and config["class"] is not MapugungunProcessor:
                    logger.info(
                        f"Applying proportional sampling (total budget: {max_examples})"
                    )
                    for split, ratio in SPLITS_RATIOS.items():
                        # Map config split names to processor split names
                        split_key = "validation" if split == "validation" else split
                        if split_key in lang_entries:
                            limit = int(max_examples * ratio)
                            lang_entries[split_key] = lang_entries[split_key][:limit]
                            logger.info(
                                f"  {split}: {len(lang_entries[split_key])} samples"
                            )

                logger.info(f"Writing manifest for {config['name']}")

                # Manifests are the single source of truth: task + language IDs are
                # written here so the training path only has to read them.
                lang = LANG_CODES[lang_code]
                for split, path in manifest_paths.items():
                    write_manifest(
                        path,
                        [normalize_entry(e, lang, task) for e in lang_entries[split]],
                    )
                    console.print(
                        f"\n[bold green]✅ Success![/bold green] Manifests written to [bold]{path}[/bold]"
                    )

                summary = build_summary(lang_entries)
                console.print(summary)
                for split in ["train", "validation", "test"]:
                    samples = lang_entries[split]
                    total_hours = sum(s["duration"] for s in samples) / 3600.0
                    logger.info(f"{split}, {len(samples)}, {total_hours:.2f}")
                progress.remove_task(progress_task)

    except Exception as e:
        console.print(f"\n[bold red]❌ Error occurred during build:[/bold red] {e}")
        logger.exception("Build failed")
        raise click.Abort()


def build_summary(entries):
    """Displays a Rich table with the stats of the built dataset."""
    table = Table(
        title="Dataset Summary", show_header=True, header_style="bold magenta"
    )
    table.add_column("Split", style="dim", width=12)
    table.add_column("Samples", justify="right")
    table.add_column("Duration (Hrs)", justify="right")

    for split in ["train", "validation", "test"]:
        samples = entries[split]
        total_hours = sum(s["duration"] for s in samples) / 3600.0
        table.add_row(split, str(len(samples)), f"{total_hours:.2f}")

    return table


if __name__ == "__main__":
    try:
        build()
    finally:
        # Bypass Python's graceful shutdown to avoid PyGILState_Release crashes
        # often caused by background threads in PyArrow/HF Datasets.
        os._exit(0)
