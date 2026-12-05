"""Langkah 12: kompilasi hasil tahap akhir (CSV + PNG). Aman dijalankan berulang; bagian yang belum ada dilewati.
Analisis ambang/kalibrasi dihitung di sini (post-hoc, dari prediksi validasi; tanpa pelatihan)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.config import prepare_environment
from src.final_report import compile_all

if __name__ == "__main__":
    prepare_environment(); compile_all()
