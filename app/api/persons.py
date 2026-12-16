"""
Person management endpoints.
"""
from __future__ import annotations

import shutil
from pathlib import Path
from typing import List, Optional

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.auth import get_current_user
from app.api.schemas import PersonCreate, PersonOut, PersonUpdate
from app.core.face_recognition_pipeline import get_pipeline
from app.core.security import get_audit_logger
from app.models import Person
from app.models.database import get_db
from config import settings

router = APIRouter(prefix="/persons", tags=["persons"])


@router.get("", response_model=List[PersonOut])
async def list_persons(
    db: AsyncSession = Depends(get_db),
    _: dict = Depends(get_current_user),
):
    result = await db.execute(select(Person).order_by(Person.name))
    return result.scalars().all()


@router.post("", response_model=PersonOut, status_code=status.HTTP_201_CREATED)
async def create_person(
    payload: PersonCreate,
    db: AsyncSession = Depends(get_db),
    _: dict = Depends(get_current_user),
):
    person = Person(**payload.model_dump())
    db.add(person)
    await db.flush()
    get_audit_logger().log("person_created", person_id=person.id, name=person.name)
    return person


@router.get("/{person_id}", response_model=PersonOut)
async def get_person(
    person_id: str,
    db: AsyncSession = Depends(get_db),
    _: dict = Depends(get_current_user),
):
    person = await db.get(Person, person_id)
    if not person:
        raise HTTPException(status_code=404, detail="Person not found")
    return person


@router.patch("/{person_id}", response_model=PersonOut)
async def update_person(
    person_id: str,
    payload: PersonUpdate,
    db: AsyncSession = Depends(get_db),
    _: dict = Depends(get_current_user),
):
    person = await db.get(Person, person_id)
    if not person:
        raise HTTPException(status_code=404, detail="Person not found")
    for field, value in payload.model_dump(exclude_none=True).items():
        setattr(person, field, value)
    await db.flush()
    get_audit_logger().log("person_updated", person_id=person.id)
    return person


@router.delete("/{person_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_person(
    person_id: str,
    db: AsyncSession = Depends(get_db),
    _: dict = Depends(get_current_user),
):
    person = await db.get(Person, person_id)
    if not person:
        raise HTTPException(status_code=404, detail="Person not found")
    # Remove face encodings
    get_pipeline().remove_person(person_id)
    # Remove photo directory if it exists
    photo_dir = settings.FACES_DIR / person_id
    if photo_dir.exists():
        shutil.rmtree(photo_dir)
    await db.delete(person)
    get_audit_logger().log("person_deleted", person_id=person_id)


@router.post("/{person_id}/photo", response_model=PersonOut)
async def upload_photo(
    person_id: str,
    file: UploadFile = File(...),
    db: AsyncSession = Depends(get_db),
    _: dict = Depends(get_current_user),
):
    """Upload a photo and register the face encoding for a person."""
    person = await db.get(Person, person_id)
    if not person:
        raise HTTPException(status_code=404, detail="Person not found")

    # Validate the extension against an image whitelist
    suffix = Path(file.filename).suffix.lower() if file.filename else ""
    if suffix not in settings.PHOTO_ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unsupported file type '{suffix or '(none)'}'. "
                f"Allowed: {', '.join(settings.PHOTO_ALLOWED_EXTENSIONS)}"
            ),
        )

    # Read with a hard size cap to prevent memory exhaustion
    max_bytes = settings.PHOTO_MAX_UPLOAD_MB * 1024 * 1024
    data = await file.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"Photo exceeds the {settings.PHOTO_MAX_UPLOAD_MB} MB size limit.",
        )

    photo_dir = settings.FACES_DIR / person_id
    photo_dir.mkdir(parents=True, exist_ok=True)
    photo_path = photo_dir / f"photo{suffix}"

    try:
        photo_path.write_bytes(data)
    except OSError as exc:
        photo_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=500,
            detail=f"Failed to save uploaded photo: {exc}",
        ) from exc

    # Register face encoding (rejects unreadable / non-image content)
    try:
        ok = get_pipeline().register_face_from_file(photo_path, person.name, person_id)
    except ValueError as exc:
        photo_path.unlink(missing_ok=True)
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if not ok:
        photo_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=422,
            detail="No face detected in the uploaded image. Please upload a clear face photo.",
        )

    person.photo_path = str(photo_path.relative_to(settings.BASE_DIR))
    person.face_encoding_path = str(settings.ENCODINGS_DIR / settings.ENCODINGS_FILE)
    await db.flush()
    return person
