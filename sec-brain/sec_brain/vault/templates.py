"""Jinja2 templates for rendering NoteContent into Obsidian Markdown notes."""

from jinja2 import Environment, StrictUndefined

_env = Environment(undefined=StrictUndefined, trim_blocks=True, lstrip_blocks=True)

# ---------------------------------------------------------------------------
# Shared base template logic (frontmatter + common sections)
# ---------------------------------------------------------------------------

_BASE = """\
---
source: {{ source_type }}
captured_at: {{ captured_at }}
tags: [{{ tags | join(", ") }}]
{% if original_url %}
original_url: {{ original_url }}
{% endif %}
---

# {{ title }}

## Summary
{{ summary }}

{% if key_points %}
## Key Points
{% for point in key_points %}
- {{ point }}
{% endfor %}
{% endif %}

{% if action_items %}
## Action Items
{% for item in action_items %}
- [ ] {{ item }}
{% endfor %}
{% endif %}
"""

# ---------------------------------------------------------------------------
# Source-specific extras appended after the base
# ---------------------------------------------------------------------------

WEB_TEMPLATE = (
    _BASE
    + """
## Source
- **URL**: {{ original_url }}
"""
)

EMAIL_TEMPLATE = (
    _BASE
    + """
## Email Details
- **From**: {{ metadata.sender }}
- **Subject**: {{ metadata.subject }}
- **Date**: {{ metadata.date }}
"""
)

TEAMS_TEMPLATE = (
    _BASE
    + """
## Meeting / Chat Details
- **Type**: {{ metadata.content_type | title }}
- **Date**: {{ metadata.date }}
{% if extra.participants %}
- **Participants**: {{ extra.participants | join(", ") }}
{% endif %}
"""
)

YOUTUBE_TEMPLATE = (
    _BASE
    + """
## Video Details
- **URL**: {{ original_url }}
{% if extra.timestamps %}
## Timestamps
{% for ts in extra.timestamps %}
- `{{ ts.time }}` — {{ ts.topic }}
{% endfor %}
{% endif %}
"""
)

DOCUMENT_TEMPLATE = (
    _BASE
    + """
## Document Details
- **File**: {{ metadata.filename }}
"""
)

# ---------------------------------------------------------------------------
# Template registry
# ---------------------------------------------------------------------------

_TEMPLATES: dict[str, str] = {
    "web": WEB_TEMPLATE,
    "outlook": EMAIL_TEMPLATE,
    "teams": TEAMS_TEMPLATE,
    "youtube": YOUTUBE_TEMPLATE,
    "document": DOCUMENT_TEMPLATE,
}


def render_note(
    source_type: str,
    title: str,
    summary: str,
    key_points: list[str],
    tags: list[str],
    action_items: list[str],
    captured_at: str,
    original_url: str = "",
    metadata: dict[str, str] | None = None,
    extra: dict[str, object] | None = None,
) -> str:
    """Render a Markdown note string from structured note data.

    Args:
        source_type: One of "web", "outlook", "teams", "youtube", "document".
        title: The note title.
        summary: 2-3 sentence summary.
        key_points: Bullet list of key insights.
        tags: List of tags (no # prefix needed).
        action_items: List of to-do items.
        captured_at: ISO-8601 timestamp string.
        original_url: Source URL if applicable.
        metadata: Source-specific metadata dict (sender, filename, etc.).
        extra: Additional fields from the AI response (timestamps, participants, etc.).

    Returns:
        Rendered Markdown string.
    """
    template_str = _TEMPLATES.get(source_type, _BASE)
    tmpl = _env.from_string(template_str)
    return tmpl.render(
        source_type=source_type,
        title=title,
        summary=summary,
        key_points=key_points,
        tags=tags,
        action_items=action_items,
        captured_at=captured_at,
        original_url=original_url,
        metadata=metadata or {},
        extra=extra or {},
    )
