"""What the answer cache stores."""

from pydantic import BaseModel, ConfigDict

from agents.retrieval.models import Passage
from agents.supervisor.state import CitedAnswer


class CachedRun(BaseModel):
    """What is stored: the answer, and the text of the passages it cites (the web shows them)."""

    model_config = ConfigDict(frozen=True)

    answer: CitedAnswer
    relevant: list[Passage]
