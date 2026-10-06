"""
Person Tagging
==============
Runtime "pin a person" feature: a tagged person is highlighted on every
screen that shows recognition results — the live camera view and playback
views alike — until the tag is explicitly removed.

The store is process-local (in-memory) and thread-safe.  Tags can be scoped
to a single camera (``camera_id``) or global (``camera_id=None``), in which
case they apply to every stream, live or playback.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple


@dataclass(frozen=True)
class PersonTag:
    """A single tag pinning a person to a screen."""

    person_id: str
    person_name: str
    camera_id: Optional[str]  # None → applies to all cameras / views
    tagged_at: float


class PersonTagStore:
    """Thread-safe in-memory registry of active person tags."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        # key: (person_id, camera_id) — camera_id may be None for global tags
        self._tags: Dict[Tuple[str, Optional[str]], PersonTag] = {}

    def tag(
        self,
        person_id: str,
        person_name: str,
        camera_id: Optional[str] = None,
    ) -> PersonTag:
        """Tag (pin) a person.  Re-tagging refreshes the timestamp."""
        with self._lock:
            tag = PersonTag(
                person_id=person_id,
                person_name=person_name,
                camera_id=camera_id,
                tagged_at=time.time(),
            )
            self._tags[(person_id, camera_id)] = tag
            return tag

    def untag(self, person_id: str, camera_id: Optional[str] = None) -> bool:
        """Remove a tag.  Returns True if a tag existed."""
        with self._lock:
            return self._tags.pop((person_id, camera_id), None) is not None

    def untag_person_everywhere(self, person_id: str) -> int:
        """Remove every tag for *person_id* (all scopes).  Returns count."""
        with self._lock:
            keys = [k for k in self._tags if k[0] == person_id]
            for k in keys:
                del self._tags[k]
            return len(keys)

    def is_tagged(self, person_id: Optional[str], camera_id: Optional[str] = None) -> bool:
        """
        Check whether *person_id* is tagged for *camera_id*.

        A person counts as tagged when a tag exists for the specific camera
        or as a global (camera_id=None) tag.
        """
        if person_id is None:
            return False
        with self._lock:
            return (person_id, camera_id) in self._tags or (person_id, None) in self._tags

    def list_tags(self, camera_id: Optional[str] = None) -> List[PersonTag]:
        """
        List active tags.

        With *camera_id* given, returns tags for that camera plus global ones.
        Without it, returns every tag.
        """
        with self._lock:
            if camera_id is None:
                return list(self._tags.values())
            return [
                t for t in self._tags.values()
                if t.camera_id is None or t.camera_id == camera_id
            ]

    def clear(self) -> None:
        with self._lock:
            self._tags.clear()


# Module-level singleton – imported by the API and streaming layers
person_tag_store = PersonTagStore()
