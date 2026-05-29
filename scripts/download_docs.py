"""
Download free WHO medical reference PDFs into data/raw/.
Run from project root with .venv active:
    python scripts/download_docs.py
"""
import urllib.request
import urllib.error
from pathlib import Path

DOCS = [
    (
        "https://apps.who.int/iris/bitstream/handle/10665/371082/WHO-MHP-HPS-EML-2023.02-eng.pdf",
        "who_essential_medicines_2023.pdf",
        "WHO Essential Medicines List 2023",
    ),
    (
        "https://apps.who.int/iris/bitstream/handle/10665/42939/9241546441.pdf",
        "who_imci_pocket_book.pdf",
        "WHO IMCI Pocket Book (Child Health)",
    ),
    (
        "https://apps.who.int/iris/bitstream/handle/10665/44053/9789241547659_eng.pdf",
        "who_model_formulary.pdf",
        "WHO Model Formulary",
    ),
    (
        "https://apps.who.int/iris/bitstream/handle/10665/354781/9789240054219-eng.pdf",
        "who_malaria_treatment_2022.pdf",
        "WHO Malaria Treatment Guidelines 2022",
    ),
    (
        "https://apps.who.int/iris/bitstream/handle/10665/259663/WHO-HIS-SDS-2017.7-eng.pdf",
        "who_sepsis_guidelines.pdf",
        "WHO Sepsis & Septic Shock Guidelines",
    ),
    (
        "https://apps.who.int/iris/bitstream/handle/10665/185987/9789241548373_eng.pdf",
        "who_oxygen_therapy.pdf",
        "WHO Oxygen Therapy for Children",
    ),
]

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)


def download(url: str, dest: Path, label: str) -> bool:
    if dest.exists():
        size_mb = dest.stat().st_size / 1e6
        print(f"  [SKIP]  {label} already exists ({size_mb:.1f} MB)")
        return True
    print(f"  [DOWN]  {label} ...")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=60) as resp, open(dest, "wb") as fh:
            total = 0
            while chunk := resp.read(65536):
                fh.write(chunk)
                total += len(chunk)
                print(f"\r         {total / 1e6:.1f} MB downloaded", end="", flush=True)
        print(f"\r  [OK]   {label} — {dest.stat().st_size / 1e6:.1f} MB")
        return True
    except urllib.error.HTTPError as e:
        print(f"\r  [FAIL] {label} — HTTP {e.code}: {e.reason}")
        print(f"         Download manually: {url}")
        return False
    except Exception as e:
        print(f"\r  [FAIL] {label} — {e}")
        return False


def main():
    print("=" * 60)
    print(" Clinical Decision Support — Medical Document Downloader")
    print("=" * 60)
    print(f" Saving to: {RAW_DIR}\n")

    ok = 0
    for url, filename, label in DOCS:
        success = download(url, RAW_DIR / filename, label)
        if success:
            ok += 1

    print(f"\n{'=' * 60}")
    print(f" Downloaded {ok}/{len(DOCS)} documents")
    print()
    if ok > 0:
        print(" Next step — ingest into the vector store:")
        print("   python -m backend.rag.ingest --source data/raw/")
    if ok < len(DOCS):
        print()
        print(" For failed downloads, visit apps.who.int/iris and search")
        print(" for the document title, then place PDFs in data/raw/")
    print("=" * 60)


if __name__ == "__main__":
    main()
