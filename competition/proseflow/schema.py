from __future__ import annotations

import json
from pathlib import Path
from typing import Literal, Optional
from pydantic import BaseModel, Field

REPO_ROOT = Path(__file__).resolve().parents[2]
PROMPTS_DIR = REPO_ROOT / "prompts"


def load_builtin_tones() -> dict[str, dict[str, str]]:
    with open(PROMPTS_DIR / "tones.json", "r", encoding="utf-8") as f:
        return json.load(f)


BUILTIN_TONES = load_builtin_tones()

InterventionLevel = Literal["light", "balanced", "deep"]


class RewriteRequest(BaseModel):
    draft: str
    tone: str = Field(
        default="editorial",
        description="Built-in tone key (e.g. scientific, business_casual) or custom tone name.",
    )
    tone_guide: Optional[str] = Field(
        default=None,
        description="Optional free-form guidance for custom/unseen tones.",
    )
    style_reference: Optional[str] = Field(
        default=None,
        description="Optional 1-3 reference paragraphs for zero-training voice matching.",
    )
    intervention: InterventionLevel = Field(default="balanced")
    instruction: Optional[str] = Field(
        default=None,
        description="Optional explicit editing instruction (used for CoEdIT/IteraTeR tracks).",
    )

    def resolved_tone_guide(self) -> Optional[str]:
        if self.tone_guide:
            return self.tone_guide
        if self.tone in BUILTIN_TONES:
            return BUILTIN_TONES[self.tone]["guide"]
        return None

    def format_user_prompt(self, include_tone_guide: bool = True) -> str:
        lines = ["<rewrite_request>"]
        lines.append(f"  <tone>{self.tone}</tone>")
        guide = self.resolved_tone_guide()
        if include_tone_guide and guide:
            lines.append(f"  <tone_guide>{guide}</tone_guide>")
        if self.instruction:
            lines.append(f"  <instruction>{self.instruction}</instruction>")
        if self.style_reference:
            lines.append(f"  <style_reference>\n{self.style_reference.strip()}\n  </style_reference>")
        lines.append(f"  <intervention>{self.intervention}</intervention>")
        lines.append("</rewrite_request>")
        lines.append("")
        lines.append("<draft>")
        lines.append(self.draft.strip())
        lines.append("</draft>")
        return "\n".join(lines)


def load_system_prompt(mode: Literal["naive", "skill", "sft"]) -> str:
    mapping = {
        "naive": PROMPTS_DIR / "naive_baseline.md",
        "skill": PROMPTS_DIR / "skill_baseline.md",
        "sft": PROMPTS_DIR / "sft_runtime.md",
    }
    return mapping[mode].read_text(encoding="utf-8").strip()
