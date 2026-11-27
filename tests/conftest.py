"""Hace importable el paquete src/enusc y fija el directorio de trabajo en la raíz del repo."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.chdir(ROOT)
