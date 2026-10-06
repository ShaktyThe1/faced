"""
Person tagging endpoints.

Tagging pins a person so they stay highlighted on screen — in the live
camera view and in playback — until the tag is removed.
"""
from __future__ import annotations

from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.auth import get_current_user
from app.api.schemas import PersonTagCreate, PersonTagOut
from app.core.person_tags import person_tag_store
from app.models import Camera, Person
from app.models.database import get_db

router = APIRouter(prefix="/tags", tags=["tags"])


@router.get("", response_model=List[PersonTagOut])
async def list_tags(
    camera_id: Optional[str] = Query(None),
    _: dict = Depends(get_current_user),
):
    """
    List active person tags.

    When *camera_id* is given, returns tags for that camera plus global tags
    (the tags that are in effect for that view).  Without it, returns all tags.
    """
    return [
        PersonTagOut(
            person_id=t.person_id,
            person_name=t.person_name,
            camera_id=t.camera_id,
            tagged_at=t.tagged_at,
        )
        for t in person_tag_store.list_tags(camera_id)
    ]


@router.post("", response_model=PersonTagOut, status_code=status.HTTP_201_CREATED)
async def create_tag(
    payload: PersonTagCreate,
    db: AsyncSession = Depends(get_db),
    _: dict = Depends(get_current_user),
):
    """Tag a person.  The tagged person is highlighted until the tag is removed."""
    person = await db.get(Person, payload.person_id)
    if not person:
        raise HTTPException(status_code=404, detail="Person not found")

    if payload.camera_id is not None:
        camera = await db.get(Camera, payload.camera_id)
        if not camera:
            raise HTTPException(status_code=404, detail="Camera not found")

    tag = person_tag_store.tag(person.id, person.name, payload.camera_id)
    return PersonTagOut(
        person_id=tag.person_id,
        person_name=tag.person_name,
        camera_id=tag.camera_id,
        tagged_at=tag.tagged_at,
    )


@router.delete("", status_code=status.HTTP_204_NO_CONTENT)
async def delete_tag(
    person_id: str = Query(...),
    camera_id: Optional[str] = Query(None),
    _: dict = Depends(get_current_user),
):
    """Remove a tag for a person (optionally scoped to one camera)."""
    if not person_tag_store.untag(person_id, camera_id):
        raise HTTPException(status_code=404, detail="Tag not found")
