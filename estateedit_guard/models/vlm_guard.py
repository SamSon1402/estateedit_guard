from dataclasses import dataclass
from PIL import Image


@dataclass
class VLMFinding:
    severity: str
    category: str
    message: str


class VisionLanguageReviewer:
    """
    Provider-independent interface for pairwise source/output review.

    A production implementation would bind this to Qwen/InternVL/an internal
    VLM and force structured JSON such as:
      {severity, changed_architecture, changed_object, explanation}
    """

    def review(self, source: Image.Image, edited: Image.Image, *, instruction: str):
        raise NotImplementedError


class DisabledVLMReviewer(VisionLanguageReviewer):
    def review(self, source: Image.Image, edited: Image.Image, *, instruction: str):
        return []
