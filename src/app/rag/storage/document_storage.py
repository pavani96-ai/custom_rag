"""Original-file storage for uploads: local folder in local mode, Cloud Storage otherwise."""

from pathlib import Path, PurePosixPath
from typing import Protocol
from uuid import UUID

from fastapi import Depends

from app.config.settings import Settings, get_settings
from app.exception_handling.exceptions import OriginalNotStoredError, StorageError
from app.rag.prompts.patterns import FILE_SIGNATURES, FILE_SUFFIX_PATTERN
from app.schema.models import UploadResult
from app.utils.fingerprint import fingerprint


def file_suffix(filename: str) -> str:
    """Return the lowercase extension with its dot, such as '.docx', or '' if it is unsafe."""
    suffix = PurePosixPath(filename).suffix.lower()
    return suffix if FILE_SUFFIX_PATTERN.match(suffix) else ""


def allowed_suffixes(settings: Settings) -> set[str]:
    """Return the accepted extensions with dots, such as {'.pdf', '.docx'}."""
    names = (part.strip().lower().lstrip(".") for part in settings.allowed_extensions.split(","))
    return {f".{name}" for name in names if name}


def validate_upload(filename: str, data: bytes, settings: Settings) -> str | None:
    """Return an error message for a file that must not be stored, or None if it is valid."""
    suffix = file_suffix(filename)
    if suffix not in allowed_suffixes(settings):
        return f"File type '{suffix or 'none'}' is not accepted."
    if len(data) > settings.max_upload_bytes:
        return f"File is larger than the {settings.max_upload_bytes // (1024 * 1024)} MB limit."
    signatures = FILE_SIGNATURES.get(suffix)
    if signatures and not data.startswith(signatures):
        return f"File content does not match a {suffix} file."
    return None


def original_key(collection_id: UUID, upload_id: str, suffix: str) -> str:
    """Return the storage key of an original, from its SHA-256 upload ID and file extension."""
    return f"collections/{collection_id}/originals/{upload_id}{suffix}"


async def require_original(
    storage: "ObjectStorage", collection_id: UUID, upload_id: str, filename: str
) -> str:
    """Return the key of a stored original, or raise OriginalNotStoredError."""
    key = original_key(collection_id, upload_id, file_suffix(filename))
    if not await storage.aexists(key):
        raise OriginalNotStoredError(upload_id)
    return key


class ObjectStorage(Protocol):
    """Write-once storage keyed by relative paths such as collections/<id>/originals/<sha>.pdf."""

    def save(self, key: str, data: bytes) -> None:
        """Write the bytes under the key, or raise StorageError."""
        ...

    def load(self, key: str) -> bytes:
        """Read the bytes stored under the key, or raise StorageError."""
        ...

    def exists(self, key: str) -> bool:
        """Return True when an object is stored under the key."""
        ...

    async def asave(self, key: str, data: bytes) -> None:
        """Async twin of save, for the API request path."""
        ...

    async def aload(self, key: str) -> bytes:
        """Async twin of load, for the API request path."""
        ...

    async def aexists(self, key: str) -> bool:
        """Async twin of exists, for the API request path."""
        ...

    async def adelete(self, key: str) -> None:
        """Remove the object under the key. A key that is not stored is not an error."""
        ...


def validate_key(key: str) -> None:
    """Reject absolute paths and parent-directory segments in storage keys."""
    parts = Path(key).parts
    if not key or key.startswith("/") or ".." in parts:
        raise StorageError(f"invalid storage key: {key!r}")


class LocalStorage:
    """Stores originals in a folder on the local disk. Used when APP_MODE is local."""

    def __init__(self, root: Path) -> None:
        """Remember the root folder; it is created on first write."""
        self.root = root

    def _path(self, key: str) -> Path:
        """Validate the key, then return its location under the root folder."""
        validate_key(key)
        return self.root / key

    def save(self, key: str, data: bytes) -> None:
        """Write the bytes to root/key, creating folders as needed."""
        path = self._path(key)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        except OSError as error:
            raise StorageError(f"could not write {key}") from error

    def load(self, key: str) -> bytes:
        """Read the bytes stored under root/key."""
        try:
            return self._path(key).read_bytes()
        except OSError as error:
            raise StorageError(f"could not read {key}") from error

    def exists(self, key: str) -> bool:
        """Return True when root/key is a file."""
        return self._path(key).is_file()

    async def asave(self, key: str, data: bytes) -> None:
        """Write the bytes to root/key. Local disk writes are short, so they run inline."""
        self.save(key, data)

    async def aload(self, key: str) -> bytes:
        """Read root/key. Local disk reads are short, so they run inline."""
        return self.load(key)

    async def aexists(self, key: str) -> bool:
        """Return True when root/key is a file."""
        return self.exists(key)

    async def adelete(self, key: str) -> None:
        """Remove root/key. A missing file is fine; local disk work is short, so it runs inline."""
        try:
            self._path(key).unlink(missing_ok=True)
        except OSError as error:
            raise StorageError(f"could not delete {key}") from error


class CloudStorage:
    """Placeholder for the Google Cloud Storage adapter. Not implemented yet."""

    def save(self, key: str, data: bytes) -> None:
        """Cloud writes are not built yet."""
        raise NotImplementedError("Cloud Storage adapter is not implemented yet")

    def load(self, key: str) -> bytes:
        """Cloud reads are not built yet."""
        raise NotImplementedError("Cloud Storage adapter is not implemented yet")

    def exists(self, key: str) -> bool:
        """Cloud lookups are not built yet."""
        raise NotImplementedError("Cloud Storage adapter is not implemented yet")

    async def asave(self, key: str, data: bytes) -> None:
        """Cloud writes are not built yet."""
        raise NotImplementedError("Cloud Storage adapter is not implemented yet")

    async def aload(self, key: str) -> bytes:
        """Cloud reads are not built yet."""
        raise NotImplementedError("Cloud Storage adapter is not implemented yet")

    async def aexists(self, key: str) -> bool:
        """Cloud lookups are not built yet."""
        raise NotImplementedError("Cloud Storage adapter is not implemented yet")

    async def adelete(self, key: str) -> None:
        """Cloud deletes are not built yet."""
        raise NotImplementedError("Cloud Storage adapter is not implemented yet")


def build_storage(settings: Settings) -> ObjectStorage:
    """Pick local folder storage for local mode, Cloud Storage in the cloud."""
    if settings.is_cloud:
        return CloudStorage()
    return LocalStorage(Path(settings.local_storage_path))


def get_storage(settings: Settings = Depends(get_settings)) -> ObjectStorage:
    """Return the storage adapter for the current settings. Used as a FastAPI dependency."""
    return build_storage(settings)


async def store_original(
    storage: ObjectStorage, collection_id: UUID, filename: str, data: bytes
) -> UploadResult:
    """Store one validated original under a key derived from its SHA-256 hash."""
    digest = fingerprint(data)
    key = original_key(collection_id, digest, file_suffix(filename))
    try:
        await storage.asave(key, data)
    except (StorageError, NotImplementedError) as error:
        return UploadResult(filename=filename, status="failed", error=str(error))
    return UploadResult(filename=filename, status="stored", upload_id=digest)
