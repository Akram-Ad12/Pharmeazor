"""Build source-grounded LLM context from semantic search results."""

import json


def _format_passage(chunk, label, score=None, match=None,
                    reason=None, text_identical=None):
    """Format one original passage without modifying its evidence."""

    lines = [
        f"--- {label} ---",
        f"Chunk ID: {chunk.get('chunk_id', 'N/A')}",
        f"Source: {chunk.get('source', 'N/A')}",
        f"Source file: {chunk.get('source_file', 'N/A')}",
        f"Authority level: {chunk.get('authority_level', 'N/A')}",
        f"Page: {chunk.get('page', 'N/A')}",
        f"Type: {chunk.get('chunk_type', 'N/A')}",
        f"Title: {chunk.get('title', 'N/A')}",
    ]

    if score is not None:
        lines.append(f"Similarity score: {score:.4f}")

    if match:
        lines.append(f"Retrieval match: {match}")

    if reason:
        lines.append(f"Grouping reason: {reason}")

    if text_identical is not None:
        lines.append(f"Same wording as primary: {text_identical}")

    metadata = chunk.get("metadata")
    if metadata:
        lines.append(
            "Additional metadata: "
            + json.dumps(metadata, ensure_ascii=False)
        )

    # Keep the original evidence exactly as stored.
    lines.extend([
        "",
        "ORIGINAL EVIDENCE:",
        chunk.get("text") or "No original text available.",
    ])

    return "\n".join(lines)


def build_context(search_output):
    """
    Convert semantic_search.search() output into structured evidence.

    All primary passages and grouped member passages are preserved.
    No clinical information is generated or inferred here.
    """

    if not isinstance(search_output, dict):
        raise TypeError("search_output must be a dictionary.")

    warnings = search_output.get("warnings", [])
    results = search_output.get("results", [])

    if search_output.get("status") != "ok" or not results:
        return {
            "status": "abstain",
            "context": (
                "NO RETRIEVED EVIDENCE. "
                "Do not provide a clinical answer based on unsupported "
                "information. Explain that the available sources do not "
                "provide sufficient evidence."
            ),
            "evidence_count": 0,
            "chunk_ids": [],
            "warnings": warnings,
        }

    sections = []
    chunk_ids = []
    seen_ids = set()

    for group_number, group in enumerate(results, start=1):
        sections.append(
            f"\n========== EVIDENCE GROUP {group_number} =========="
        )

        primary = group.get("chunk", {})
        primary_id = primary.get("chunk_id")

        if primary_id and primary_id not in seen_ids:
            sections.append(
                _format_passage(
                    primary,
                    "PRIMARY PASSAGE",
                    score=group.get("score"),
                    match=group.get("match"),
                )
            )
            seen_ids.add(primary_id)
            chunk_ids.append(primary_id)

        for member in group.get("members", []):
            chunk = member.get("chunk", {})
            chunk_id = chunk.get("chunk_id")

            # Avoid repeating the same chunk ID, not different passages.
            if chunk_id and chunk_id in seen_ids:
                continue

            sections.append(
                _format_passage(
                    chunk,
                    "ADDITIONAL GROUPED PASSAGE",
                    score=member.get("score"),
                    reason=member.get("reason"),
                    text_identical=member.get("text_identical"),
                )
            )

            if chunk_id:
                seen_ids.add(chunk_id)
                chunk_ids.append(chunk_id)

    context = "\n\n".join(sections)

    if warnings:
        context += "\n\nRETRIEVAL WARNINGS:\n"
        context += "\n".join(f"- {warning}" for warning in warnings)

    return {
        "status": "ok",
        "context": context,
        "evidence_count": len(chunk_ids),
        "chunk_ids": chunk_ids,
        "warnings": warnings,
    }


def build_messages(question, search_output):
    """Prepare system and user messages for the project LLM."""

    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    built = build_context(search_output)

    system_prompt = (
        "Tu es un assistant documentaire destiné aux professionnels "
        "de santé. Réponds dans la langue de la question. "
        "Utilise uniquement les éléments des sources fournis dans le "
        "contexte. N'invente aucune interaction, dose, recommandation "
        "ou information médicale. "
        "Distingue clairement les informations documentées des "
        "informations absentes. Si les sources ne permettent pas de "
        "répondre, indique-le explicitement. "
        "Pour chaque information factuelle, cite le nom de la source, "
        "la page si disponible et le Chunk ID. "
        "Ne présente jamais le score de similarité comme une probabilité "
        "ou comme un niveau de risque clinique."
    )

    user_prompt = (
        f"QUESTION:\n{question.strip()}\n\n"
        f"RETRIEVED CONTEXT:\n{built['context']}"
    )

    return {
        "status": built["status"],
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "evidence_count": built["evidence_count"],
        "chunk_ids": built["chunk_ids"],
        "warnings": built["warnings"],
    }
