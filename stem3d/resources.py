"""Locations of the data files shipped inside the package."""

from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
PROTOCOLS = DATA / "protocols"
TEMPLATES = DATA / "templates"
DEMO_IMAGES = DATA / "mo_demo"
DEMO_SESSION = PROTOCOLS / "mo_complete_image_routes.session.json"
CRYSTAL_DISPLAY = PROTOCOLS / "mo_crystal_display.json"
