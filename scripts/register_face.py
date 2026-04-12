#!/usr/bin/env python3
"""
Register a face from a local image file.

Usage:
    python scripts/register_face.py --name "Alice Smith" \
        --employee-id EMP001 --photo /path/to/photo.jpg
"""
from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import settings
from app.core.face_recognition_pipeline import FaceRecognitionPipeline
from app.models.database import AsyncSessionLocal, init_db
from app.models import Person


async def register(name: str, employee_id: str | None, photo_path: str) -> None:
    await init_db()

    photo = Path(photo_path)
    if not photo.exists():
        print(f"Error: photo not found: {photo}")
        sys.exit(1)

    pipeline = FaceRecognitionPipeline()

    async with AsyncSessionLocal() as db:
        person = Person(name=name, employee_id=employee_id)
        db.add(person)
        await db.flush()

        ok = pipeline.register_face_from_file(photo, name, person.id)
        if not ok:
            print("Error: no face detected in the image.")
            await db.rollback()
            sys.exit(1)

        person.photo_path = str(photo)
        person.face_encoding_path = str(settings.ENCODINGS_DIR / settings.ENCODINGS_FILE)
        await db.commit()

    print(f"Registered '{name}' (id={person.id})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Register a face in the attendance system.")
    parser.add_argument("--name", required=True, help="Full name")
    parser.add_argument("--employee-id", default=None)
    parser.add_argument("--photo", required=True, help="Path to face photo")
    args = parser.parse_args()
    asyncio.run(register(args.name, args.employee_id, args.photo))


if __name__ == "__main__":
    main()
