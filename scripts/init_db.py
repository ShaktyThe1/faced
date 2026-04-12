#!/usr/bin/env python3
"""Initialise (or reset) the database."""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.models.database import init_db


async def main() -> None:
    print("Initialising database …")
    await init_db()
    print("Done.")


if __name__ == "__main__":
    asyncio.run(main())
