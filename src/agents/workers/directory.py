"""Where the workers are: their names and addresses, defined once (the registry is in settings).

`AGENT_WORKER_URLS` maps each worker name to the URL it listens on; Compose overrides the hosts.
A worker's MCP tools are at `<url>/mcp/`, its A2A endpoint at `<url>/`, and its agent card at
`<url>/.well-known/agent-card.json`. Nothing else in the agents hard-codes a name or an address.
"""

from urllib.parse import urlparse

from app.config.settings import Settings

RETRIEVAL = "retrieval"
GRADER = "grader"
SYNTHESIZER = "synthesizer"
DISCOVERY = "discovery"
INGESTION = "ingestion"
WORKER_NAMES = (RETRIEVAL, GRADER, SYNTHESIZER, DISCOVERY, INGESTION)

DESCRIPTIONS = {
    RETRIEVAL: "Reads the collection through the RAG: passages, answers, document list.",
    GRADER: "Grades passages, rewrites queries, classifies questions, asks for new papers.",
    SYNTHESIZER: "Writes the cited answer and rejects a citation that is not a given passage.",
    DISCOVERY: "Finds arXiv papers the collection lacks and has them queued for ingestion.",
    INGESTION: "Queues papers for background ingestion, within the daily cap.",
}


def worker_url(settings: Settings, name: str) -> str:
    """Return the base URL of the worker, without a trailing slash; raise when it is unset."""
    url = settings.agent_worker_urls.get(name)
    if not url:
        raise ValueError(f"AGENT_WORKER_URLS has no address for the {name} worker.")
    return url.rstrip("/")


def worker_port(settings: Settings, name: str) -> int:
    """Return the port the worker listens on, from its URL."""
    port = urlparse(worker_url(settings, name)).port
    if port is None:
        raise ValueError(f"The {name} worker's URL in AGENT_WORKER_URLS needs a port.")
    return port


def allowed_hosts(settings: Settings) -> list[str]:
    """Return the Host header values a worker accepts: every worker's host:port (one registry)."""
    return [urlparse(url).netloc for url in settings.agent_worker_urls.values()]
