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
from app.core.face_recognition_pipeline import FaceRecognitionPipeline
from app.models import Person
from app.models.database import get_db
from config import settings

router = APIRouter(prefix="/persons", tags=["persons"])

_pipeline = FaceRecognitionPipeline()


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
    _pipeline.remove_person(person_id)
    # Remove photo directory if it exists
    photo_dir = settings.FACES_DIR / person_id
    if photo_dir.exists():
        shutil.rmtree(photo_dir)
    await db.delete(person)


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

    # Save the uploaded image
    suffix = Path(file.filename).suffix if file.filename else ".jpg"
    photo_dir = settings.FACES_DIR / person_id
    photo_dir.mkdir(parents=True, exist_ok=True)
    photo_path = photo_dir / f"photo{suffix}"

    try:
        with open(photo_path, "wb") as fh:
            shutil.copyfileobj(file.file, fh)
    except OSError as exc:
        photo_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=500,
            detail=f"Failed to save uploaded photo: {exc}",
        ) from exc

    # Register face encoding
    ok = _pipeline.register_face_from_file(photo_path, person.name, person_id)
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
