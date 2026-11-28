"""Optional helper: dump all tables in data/raw/dgca_pdfs/*.pdf to data/interim/dgca_pdf_tables_raw.csv."""
import _bootstrap  # noqa: F401
from src.data_collection.dgca_pdf import extract_pdf_tables

if __name__ == "__main__":
    extract_pdf_tables()
