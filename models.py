# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

"""
Data models for the Email Triage Environment.
"""

from openenv.core.env_server.types import Action, Observation
from pydantic import Field
from typing import Dict, Any, Optional, Literal, List


class EmailTriageAction(Action):
    """Action for Email Triage Environment"""

    action_type: Literal["classify", "reply", "archive", "forward", "snooze", "delete"] = Field(
        ..., description="Main action to take"
    )
    classification: Optional[Literal["spam", "important", "promotional", "personal", "work"]] = Field(
        None, description="Email category"
    )
    reply_draft: Optional[str] = Field(
        None, description="Reply text (only if action_type=reply)"
    )


class EmailTriageObservation(Observation):
    """Observation for Email Triage Environment"""

    current_email: Dict[str, Any] = Field(..., description="Email being processed")
    inbox_summary: str = Field(..., description="Summary of previous actions")
    available_actions: List[str] = Field(default=["classify", "reply", "archive", "forward", "snooze", "delete"])