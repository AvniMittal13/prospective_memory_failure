"""IFEval compliance evaluation.

Public API:
    check_ifeval_strict(response, instruction_id, kwargs) -> bool
    check_ifeval_loose(response, instruction_id, kwargs) -> bool
"""

from .registry import check_ifeval as check_ifeval_strict
from .loose import check_ifeval_loose

__all__ = ["check_ifeval_strict", "check_ifeval_loose"]
