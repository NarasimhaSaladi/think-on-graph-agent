from dataclasses import dataclass
from tog.models.entity import Entity
from tog.models.relation import Relation

@dataclass
class Triple:
    """
    A class representing a triple consisting of a subject, predicate, and object.
    """
    subject: Entity
    predicate: Relation
    object: Entity
    metadata: dict = None

    @property
    def is_reversed(self) -> bool:
        """True if the path crosses this relation against its direction in the graph."""
        return (
            self.predicate is not None
            and self.object is not None
            and self.predicate.source_id == self.object.id
            and self.predicate.source_id != self.subject.id
        )

