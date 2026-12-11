"""Download one document from a web link for upload, refusing addresses inside our network.

A link makes the server fetch a URL a user chose (SSRF), so every hop is checked: http or https
on the default ports, no password in the address, and a host that resolves only to public
addresses. The connection goes to the address that was checked, not to a second lookup, so a host
that changes its answer cannot slip in (DNS rebinding); the certificate is still checked against
the host name. Redirects are followed by hand and each one is checked again. The body is cut off at
MAX_UPLOAD_BYTES and the whole download must finish within URL_FETCH_TIMEOUT_S.
"""

import asyncio
import ipaddress
import socket
from email.message import Message
from pathlib import PurePosixPath
from urllib.parse import unquote

import httpx

from app.config.settings import Settings
from app.observability.logs import get_logger
from app.rag.prompts.patterns import LINK_CONTENT_TYPES
from app.rag.storage.document_storage import allowed_suffixes, file_suffix

logger = get_logger(__name__)

REDIRECT_STATUS = frozenset({301, 302, 303, 307, 308})
DEFAULT_PORTS = frozenset({None, 80, 443})


class LinkError(Exception):
    """A link that cannot be fetched. The message is safe to show to the user."""


async def fetch_link(
    link: str, settings: Settings, transport: httpx.AsyncBaseTransport | None = None
) -> tuple[str, bytes]:
    """Download the link and return (filename, bytes). Raises LinkError with a reason."""
    try:
        async with asyncio.timeout(settings.url_fetch_timeout_s):
            return await _follow(link, settings, transport)
    except TimeoutError as error:
        raise LinkError("The link took too long to download.") from error
    except httpx.HTTPError as error:
        raise LinkError(f"The link could not be downloaded ({type(error).__name__}).") from error


async def _follow(
    link: str, settings: Settings, transport: httpx.AsyncBaseTransport | None
) -> tuple[str, bytes]:
    """Fetch the link, following redirects by hand and checking every hop."""
    url = _checked_url(link)
    async with httpx.AsyncClient(
        timeout=settings.url_fetch_timeout_s, transport=transport, trust_env=False
    ) as client:
        for _ in range(settings.url_fetch_max_redirects + 1):
            address = await _public_address(url.host)
            status, headers, data = await _get_once(client, url, address, settings)
            if status in REDIRECT_STATUS and "location" in headers:
                url = _checked_url(str(url.join(headers["location"])))
                continue
            if status != 200:
                raise LinkError(f"The link answered HTTP {status}.")
            logger.info("link_fetched", bytes=len(data))
            return _filename(url, headers, settings), data
    raise LinkError("The link redirects too many times.")


def _checked_url(link: str) -> httpx.URL:
    """Parse the link and refuse anything but a plain http(s) address on a default port."""
    try:
        url = httpx.URL(link.strip())
    except httpx.InvalidURL as error:
        raise LinkError("This is not a valid link.") from error
    if url.scheme not in {"http", "https"} or not url.host:
        raise LinkError("Only http and https links are accepted.")
    if url.userinfo:
        raise LinkError("Links with a user name or password are not accepted.")
    if url.port not in DEFAULT_PORTS:
        raise LinkError("Only links on the default web ports are accepted.")
    return url


async def _public_address(host: str) -> str:
    """Resolve the host and return one address, refusing a host with any non-public address."""
    try:
        infos = await asyncio.get_running_loop().getaddrinfo(host, None, type=socket.SOCK_STREAM)
    except OSError as error:
        raise LinkError("The link's host could not be found.") from error
    addresses = [info[4][0].split("%")[0] for info in infos]
    if not addresses or not all(ipaddress.ip_address(a).is_global for a in addresses):
        raise LinkError("This link points to a private or internal address.")
    return addresses[0]


async def _get_once(
    client: httpx.AsyncClient, url: httpx.URL, address: str, settings: Settings
) -> tuple[int, httpx.Headers, bytes]:
    """Send one GET to the checked address and read the body up to the upload size limit."""
    async with client.stream(
        "GET", url.copy_with(host=address), headers={"Host": url.netloc.decode()},
        extensions={"sni_hostname": url.host},
    ) as response:
        if response.status_code != 200:
            return response.status_code, response.headers, b""
        data = bytearray()
        async for chunk in response.aiter_bytes():
            data.extend(chunk)
            if len(data) > settings.max_upload_bytes:
                limit_mb = settings.max_upload_bytes // (1024 * 1024)
                raise LinkError(f"The file is larger than the {limit_mb} MB limit.")
        return response.status_code, response.headers, bytes(data)


def _filename(url: httpx.URL, headers: httpx.Headers, settings: Settings) -> str:
    """Name the download from its Content-Disposition or address, adding a suffix from its type."""
    message = Message()
    message["content-disposition"] = headers.get("content-disposition", "")
    name = PurePosixPath(message.get_filename() or unquote(url.path)).name
    if file_suffix(name) in allowed_suffixes(settings):
        return name
    content_type = headers.get("content-type", "").split(";")[0].strip().lower()
    suffix = LINK_CONTENT_TYPES.get(content_type, "")
    return f"{PurePosixPath(name).stem or url.host}{suffix}" if suffix else name
