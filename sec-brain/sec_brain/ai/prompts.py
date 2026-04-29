"""Prompt templates for every summarisation use-case.

All prompts are plain strings (no Jinja2 needed here — keep it simple).
Import the constants you need; pass them to AzureAIClient.complete().
"""

# ---------------------------------------------------------------------------
# Shared system prompt (used as a base for all calls)
# ---------------------------------------------------------------------------

BASE_SYSTEM_PROMPT = (
    "You are a knowledge assistant that helps build a personal second brain. "
    "Your role is to extract the most important information from provided content, "
    "identify key insights, decisions, and action items, and return structured output "
    "that will be saved as a Markdown note in Obsidian. "
    "Be concise, factual, and never invent information not present in the source."
)

# ---------------------------------------------------------------------------
# Web page / article
# ---------------------------------------------------------------------------

WEB_SYSTEM_PROMPT = BASE_SYSTEM_PROMPT

WEB_USER_TEMPLATE = """
Analyse the following web page content and return a JSON object with these fields:
- "title": short descriptive title (max 10 words)
- "summary": 2-3 sentence overview of the main content
- "key_points": list of 3-7 bullet points with the most important insights
- "tags": list of 3-6 lowercase hyphenated tags (e.g. "machine-learning", "security")
- "action_items": list of any to-dos or follow-ups mentioned (empty list if none)

Return ONLY valid JSON, no explanation or markdown fences.

URL: {url}

Content:
{content}
"""

# ---------------------------------------------------------------------------
# Email
# ---------------------------------------------------------------------------

EMAIL_SYSTEM_PROMPT = BASE_SYSTEM_PROMPT

EMAIL_USER_TEMPLATE = """
Analyse the following email and return a JSON object with these fields:
- "title": short descriptive subject line (max 10 words)
- "summary": 2-3 sentence overview of the email's purpose and outcome
- "key_points": list of 3-5 most important points
- "tags": list of 3-5 lowercase hyphenated tags
- "action_items": list of tasks or follow-ups EXPLICITLY stated or directly requested in the email. \
Return an empty list [] if none are clearly present — do NOT infer or invent tasks.

Return ONLY valid JSON, no explanation or markdown fences.

From: {sender}
Subject: {subject}
Date: {date}

Body:
{body}
"""

# ---------------------------------------------------------------------------
# Teams chat / meeting transcript
# ---------------------------------------------------------------------------

TEAMS_SYSTEM_PROMPT = BASE_SYSTEM_PROMPT

TEAMS_USER_TEMPLATE = """
Analyse the following Microsoft Teams {content_type} and return a JSON object:
- "title": short descriptive title (max 10 words)
- "summary": 2-3 sentence overview of what was discussed and decided
- "key_points": list of 3-7 important points or decisions
- "tags": list of 3-5 lowercase hyphenated tags
- "action_items": list of action items EXPLICITLY stated in the content, with assignee if named \
(e.g. "John: review PR"). Return an empty list [] if no action items are clearly stated — \
do NOT invent or infer tasks.
- "participants": list of participant names that actually appear in the content. \
Return an empty list [] if no names are identifiable — do NOT invent names.

IMPORTANT: Only include information that is explicitly present in the content. \
Never fabricate names, tasks, or details.

Return ONLY valid JSON, no explanation or markdown fences.

{content_type_label}: {title}
Date: {date}

Content:
{content}
"""

# ---------------------------------------------------------------------------
# YouTube video
# ---------------------------------------------------------------------------

YOUTUBE_SYSTEM_PROMPT = BASE_SYSTEM_PROMPT

YOUTUBE_USER_TEMPLATE = """
Analyse the following YouTube video transcript and return a JSON object:
- "title": short descriptive title (max 10 words)
- "summary": 2-3 sentence overview of the video's main topic and takeaways
- "key_points": list of 4-8 most important insights or concepts covered
- "tags": list of 3-6 lowercase hyphenated tags
- "action_items": list of any recommended actions or resources mentioned
- "timestamps": list of objects with "time" (e.g. "01:05:30") and "topic" for major \
sections. ONLY use timestamps that appear literally in the transcript as [HH:MM:SS] \
markers — do NOT invent or estimate times.

Return ONLY valid JSON, no explanation or markdown fences.

Video URL: {url}
Video Title: {video_title}

Transcript:
{transcript}
"""

YOUTUBE_CHUNK_SYSTEM_PROMPT = BASE_SYSTEM_PROMPT

YOUTUBE_CHUNK_USER_TEMPLATE = """
This is chunk {chunk_num} of {total_chunks} from a YouTube video transcript.
Extract information from this chunk only and return a JSON object:
- "summary": 1-2 sentence summary of what is covered in this section
- "key_points": list of up to 5 important insights from this section
- "action_items": list of any recommended actions or resources mentioned (empty list if none)
- "timestamps": list of objects with "time" and "topic" for major topic shifts in this \
section. ONLY use timestamps that appear literally as [HH:MM:SS] in the text — do NOT \
invent or estimate times.

Return ONLY valid JSON, no explanation or markdown fences.

Video URL: {url}
Video Title: {video_title}
Chunk {chunk_num}/{total_chunks}:

{transcript}
"""

YOUTUBE_MERGE_SYSTEM_PROMPT = BASE_SYSTEM_PROMPT

YOUTUBE_MERGE_USER_TEMPLATE = """
Below are summaries of {total_chunks} sequential chunks of a YouTube video.
Combine them into a single final JSON object:
- "title": short descriptive title for the whole video (max 10 words)
- "summary": 3-4 sentence overview of the entire video
- "key_points": list of 6-10 most important insights across all chunks (deduplicated)
- "tags": list of 4-6 lowercase hyphenated tags
- "action_items": deduplicated list of all recommended actions or resources mentioned
- "timestamps": pick the 10-15 most significant topic shifts across all chunks, sorted by \
time. Use only timestamps that appeared as [HH:MM:SS] markers in the original transcript.

Return ONLY valid JSON, no explanation or markdown fences.

Video URL: {url}
Video Title: {video_title}

Chunk summaries:
{chunk_summaries}
"""

# ---------------------------------------------------------------------------
# Document (PDF / Word)
# ---------------------------------------------------------------------------

DOCUMENT_SYSTEM_PROMPT = BASE_SYSTEM_PROMPT

DOCUMENT_USER_TEMPLATE = """
Analyse the following document content and return a JSON object:
- "title": short descriptive title (max 10 words)
- "summary": 2-4 sentence overview of the document's purpose and main findings
- "key_points": list of 4-8 most important points
- "tags": list of 3-6 lowercase hyphenated tags
- "action_items": list of any recommendations, tasks, or next steps

Return ONLY valid JSON, no explanation or markdown fences.

File: {filename}

Content:
{content}
"""

DOCUMENT_CHUNK_SYSTEM_PROMPT = BASE_SYSTEM_PROMPT

DOCUMENT_CHUNK_USER_TEMPLATE = """
This is chunk {chunk_num} of {total_chunks} from a document.
Extract information from this section only and return a JSON object:
- "summary": 1-2 sentence summary of what is covered in this section
- "key_points": list of up to 5 important points or findings from this section
- "action_items": list of any recommendations, tasks, or next steps mentioned \
(empty list if none)

Return ONLY valid JSON, no explanation or markdown fences.

File: {filename}
Chunk {chunk_num}/{total_chunks}:

{content}
"""

DOCUMENT_MERGE_SYSTEM_PROMPT = BASE_SYSTEM_PROMPT

DOCUMENT_MERGE_USER_TEMPLATE = """
Below are summaries of {total_chunks} sequential sections of a document.
Combine them into a single final JSON object:
- "title": short descriptive title for the whole document (max 10 words)
- "summary": 3-4 sentence overview of the entire document's purpose and main findings
- "key_points": list of 6-10 most important points across all sections (deduplicated)
- "tags": list of 3-6 lowercase hyphenated tags
- "action_items": deduplicated list of all recommendations, tasks, or next steps

Return ONLY valid JSON, no explanation or markdown fences.

File: {filename}

Section summaries:
{chunk_summaries}
"""
