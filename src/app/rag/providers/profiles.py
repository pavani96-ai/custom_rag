"""Embedding profiles (owner, 2026-12-11): one embedding model at one vector size.

A collection reads and writes its chunks' vectors under its profile. The default profile is the
configured EMBEDDING_MODEL and EMBEDDING_DIMENSION, stored on the chunk as `embedding` and
searched through the `chunk_embedding` index. Any other profile `model:dimension` has its own
chunk property and vector index, so the default vectors keep serving while it is built.
"""

import re
from dataclasses import dataclass

from app.config.settings import Settings

DEFAULT_PROFILE = "default"
DEFAULT_PROPERTY = "embedding"
DEFAULT_INDEX = "chunk_embedding"


@dataclass(frozen=True)
class EmbeddingProfile:
    """The model, vector size, chunk property and vector index name of one profile."""

    profile_id: str
    model: str
    dimension: int
    property: str
    index: str


def spec_of(model: str, dimension: int) -> str:
    """Return the text form of a profile, such as gemini-embedding-001:768."""
    return f"{model}:{dimension}"


def _slug(spec: str) -> str:
    """Return a spec as letters, digits and underscores, safe in a property or index name."""
    return re.sub(r"\W+", "_", spec).strip("_")


def default_profile(settings: Settings) -> EmbeddingProfile:
    """Return the profile of the configured embedding model."""
    return EmbeddingProfile(
        DEFAULT_PROFILE, settings.embedding_model, settings.embedding_dimension,
        DEFAULT_PROPERTY, DEFAULT_INDEX,
    )


def profile_for(
    settings: Settings, profile_id: str, stored: bool = False
) -> EmbeddingProfile:
    """Return the profile with this ID, or raise ValueError when it is not offered.

    The ID is DEFAULT_PROFILE, or a spec listed in EMBEDDING_PROFILE_OPTIONS; a spec equal to
    the configured model is the default profile. A profile already stored on a collection
    (stored=True) was checked when it was chosen, so it stays usable if the list changes.
    """
    base = default_profile(settings)
    if profile_id in (DEFAULT_PROFILE, spec_of(base.model, base.dimension)):
        return base
    if not stored and profile_id not in settings.embedding_profile_options:
        raise ValueError(f"Unknown embedding profile {profile_id!r}.")
    model, _, size = profile_id.rpartition(":")
    slug = _slug(profile_id)
    return EmbeddingProfile(
        profile_id, model, int(size), f"embedding_{slug}", f"chunk_embedding_{slug}"
    )


def settings_for(settings: Settings, profile: EmbeddingProfile) -> Settings:
    """Return the settings with the profile's model and dimension, for building its embedder."""
    return settings.model_copy(
        update={"embedding_model": profile.model, "embedding_dimension": profile.dimension}
    )
