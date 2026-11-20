import tarfile
from pathlib import Path

import tqdm


def extract_tgz(file_path: Path, dest_dir: Path):
    """
    Extracts a .tgz file to the destination directory.
    """
    try:
        with tarfile.open(file_path, "r:gz") as tar:
            tar.extractall(path=dest_dir, filter="data")
    except Exception as e:
        raise RuntimeError(f"Failed to extract {file_path}: {e}")


def extract_dataset(lang_code: str, registry: dict):
    """
    Handles extraction of all datasets for a given language, including multipart archives.
    """
    if lang_code not in registry:
        return

    config = registry[lang_code]
    dest_dir = Path(config["dest_dir"])

    # 1. Find all files in the destination directory
    all_files = [f for f in dest_dir.glob("*") if f.is_file()]

    # 2. Identify multipart archives by looking for .part00, .part01, etc.
    # We group files that share the same base name before the .partXX suffix
    multipart_groups = {}
    for file in all_files:
        if ".tgz.part" in file.name:
            base_name = file.name.split(".tgz.part")[0] + ".tgz"
            multipart_groups.setdefault(base_name, []).append(file)

    # 3. Concatenate and extract multipart archives.
    # The combined archive is written to a unique temp name so it can never
    # collide with a standalone archive of the same base name (which may still
    # exist on disk as a leftover from a previously failed run).
    for base_filename, parts in multipart_groups.items():
        combined_tgz = dest_dir / (base_filename + ".combining.tmp")
        try:
            # Sort parts to ensure they are joined in the correct order (.part00, .part01...)
            parts.sort()

            with open(combined_tgz, "wb") as outfile:
                for part_path in parts:
                    with open(part_path, "rb") as infile:
                        while True:
                            chunk = infile.read(1024 * 1024)
                            if not chunk:
                                break
                            outfile.write(chunk)

            with tqdm.tqdm(total=None, desc=f"Extracting {base_filename}..."):
                extract_tgz(combined_tgz, dest_dir)
        finally:
            # Always remove the large temp archive, even on failure, to free space
            if combined_tgz.exists():
                combined_tgz.unlink()

    # 4. Extract standalone archives (not parts, and not the base of a
    # multipart group - a combined archive with that name would be redundant
    # and potentially a corrupted leftover from an interrupted run).
    for file in all_files:
        is_archive = file.name.endswith(".tgz") or file.name.endswith(".tar.gz")
        if (
            is_archive
            and ".part" not in file.name
            and file.name not in multipart_groups
        ):
            with tqdm.tqdm(total=None, desc=f"Extracting {file.name}..."):
                extract_tgz(file, dest_dir)
