import os
import pandas as pd
from pypdf import PdfReader

SUPPORTED_EXTENSIONS = [".pdf", ".csv", ".txt", ".md"]

def extract_sample(file_path: str) -> dict:
    """
    The Pre-processing Bouncer.
    Accepts a file path, detects its type, extracts a stratified
    sample, and returns a dict with raw text + metadata for the agent.
    """
    ext = os.path.splitext(file_path)[1].lower()

    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type: '{ext}'. "
            f"Supported types: {SUPPORTED_EXTENSIONS}"
        )

    print(f"[Preprocessor] Detected file type: '{ext}'")

    if ext == ".pdf":
        return _sample_pdf(file_path)
    elif ext == ".csv":
        return _sample_csv(file_path)
    elif ext in [".txt", ".md"]:
        return _sample_text(file_path)


def _sample_pdf(file_path: str) -> dict:
    """Stratified sampling: pages 1, 2, middle, last."""
    reader = PdfReader(file_path)
    total_pages = len(reader.pages)
    print(f"[Preprocessor] PDF has {total_pages} pages. Extracting stratified sample...")

    # build stratified index list — always unique, always sorted
    indices = sorted(set([
        0,
        min(1, total_pages - 1),
        total_pages // 2,
        total_pages - 1,
    ]))

    sample_text = ""
    for i in indices:
        text = reader.pages[i].extract_text() or ""
        sample_text += f"\n--- Page {i+1} ---\n{text[:800]}"

    return {
        "file_path": file_path,
        "extension": ".pdf",
        "total_pages": total_pages,
        "sample_text": sample_text.strip(),
    }


def _sample_csv(file_path: str) -> dict:
    """Extract first 10 rows as readable string."""
    df = pd.read_csv(file_path)
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    total_rows = len(df)
    print(f"[Preprocessor] CSV has {total_rows} rows. Extracting first 10...")

    sample_text = f"Columns: {list(df.columns)}\n\nFirst 10 rows:\n"
    sample_text += df.head(10).to_string(index=False)

    return {
        "file_path": file_path,
        "extension": ".csv",
        "total_rows": total_rows,
        "sample_text": sample_text.strip(),
    }


def _sample_text(file_path: str) -> dict:
    """
    Stratified sampling for TXT/MD:
    Extract beginning, middle, and end chunks.
    """
    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        full_text = f.read()

    total_chars = len(full_text)
    print(f"[Preprocessor] Text file has {total_chars} characters. Extracting stratified sample...")

    chunk = 800  # characters per sample window

    beginning = full_text[:chunk]
    middle_start = max(0, total_chars // 2 - chunk // 2)
    middle = full_text[middle_start: middle_start + chunk]
    end = full_text[max(0, total_chars - chunk):]

    sample_text = (
        f"\n--- Beginning ---\n{beginning}"
        f"\n--- Middle ---\n{middle}"
        f"\n--- End ---\n{end}"
    )

    return {
        "file_path": file_path,
        "extension": os.path.splitext(file_path)[1].lower(),
        "total_chars": total_chars,
        "sample_text": sample_text.strip(),
    }