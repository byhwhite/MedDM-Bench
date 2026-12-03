"""Model-assisted candidate structuring with strict local acceptance gates."""

from .normalization import DraftNormalizationError, NormalizationAudit, normalize_provider_draft
from .schemas import ExistingItemReview, StructureProposal, StructuringReviewRecord
from .structuring import CandidateEnvelope, StructuringStats, normalize_candidate, structure_candidates

__all__ = [
    "CandidateEnvelope",
    "DraftNormalizationError",
    "ExistingItemReview",
    "NormalizationAudit",
    "StructureProposal",
    "StructuringReviewRecord",
    "StructuringStats",
    "normalize_candidate",
    "normalize_provider_draft",
    "structure_candidates",
]
