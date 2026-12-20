from database import (
    Feedback,
    SessionLocal,
    encode_document_ids,
    record_negative_documents,
)

# Callback payloads are formatted as "fb_<action>_<history_id>" (see bot.py).
_CALLBACK_PREFIX = "fb"
_VALID_ACTIONS = ("like", "dislike")


class FeedbackCallbackError(ValueError):
    """Raised when a Telegram feedback callback payload is malformed."""


def parse_feedback_callback(data: str) -> tuple[str, int]:
    """Parse a ``fb_<action>_<history_id>`` callback payload.

    Returns ``(action, history_id)`` where ``action`` is ``"like"`` or
    ``"dislike"``. Raises :class:`FeedbackCallbackError` for any malformed
    payload (wrong prefix, missing/unknown action, missing or non-numeric id,
    or stray extra segments) so callers never hit an unguarded ``IndexError``
    or ``ValueError``.

    Importable with no environment configured: it touches neither the database
    nor any network client.
    """
    if not isinstance(data, str):
        raise FeedbackCallbackError(f"Feedback callback must be a string, got {type(data)!r}")

    # Split into at most 3 parts; the id segment must then be a bare integer,
    # which rejects trailing junk such as "fb_like_1_2".
    parts = data.split("_", 2)
    if len(parts) != 3 or parts[0] != _CALLBACK_PREFIX:
        raise FeedbackCallbackError(f"Malformed feedback callback: {data!r}")

    _, action, raw_id = parts
    if action not in _VALID_ACTIONS:
        raise FeedbackCallbackError(f"Unknown feedback action {action!r} in {data!r}")
    # Optional ``:<id>,<id>`` names documents. The history id stays the
    # integer before that colon. An underscore after the id is still junk.
    history_id, _sep, _named = raw_id.partition(":")
    if not history_id.isdigit():
        raise FeedbackCallbackError(f"Non-numeric feedback id {raw_id!r} in {data!r}")

    return action, int(history_id)


def named_callback_document_ids(data: str) -> list[str] | None:
    """Ids named after the history id, or None when the payload names none.

    ``fb_dislike_7:doc-a,doc-b`` names two ids. ``fb_dislike_7`` names none,
    and the caller keeps whatever the message itself cited.
    """
    if not isinstance(data, str):
        return None
    parts = data.split("_", 2)
    if len(parts) != 3:
        return None
    _history, sep, named = parts[2].partition(":")
    if not sep:
        return None
    return [part.strip() for part in named.split(",") if part.strip()]


def keep_cited_document_ids(
    named: list[str], cited: list[str]
) -> tuple[list[str], list[str]]:
    """Split ``named`` into ids the message cited and ids it did not.

    The first list is safe to store and to penalise. The second is dropped.
    """
    allowed = {str(item) for item in cited}
    kept: list[str] = []
    ignored: list[str] = []
    seen: set[str] = set()
    for raw in named:
        document_id = str(raw).strip()
        if not document_id or document_id in seen:
            continue
        seen.add(document_id)
        if document_id in allowed:
            kept.append(document_id)
        else:
            ignored.append(document_id)
    return kept, ignored


def save_feedback(
    chat_id: int,
    user_id: str,
    is_positive: bool,
    correction: str,
    document_ids: list,
    question: str | None = None,
):
    stored_question = question.strip() if isinstance(question, str) else None
    if not stored_question:
        stored_question = None
    db = SessionLocal()
    try:
        # chat_id is the bot message id. A second thumbs-down on that message
        # is the same vote, so it does not add another penalty.
        if not is_positive:
            already = (
                db.query(Feedback)
                .filter(Feedback.chat_id == chat_id, Feedback.is_positive.is_(False))
                .first()
            )
            if already is not None:
                return
        feedback = Feedback(
            chat_id=chat_id,
            user_id=user_id,
            is_positive=is_positive,
            correction=correction,
            # Coerce ids to str so non-string ids (e.g. ints) don't raise TypeError.
            document_ids=encode_document_ids(document_ids),
            question=stored_question,
        )
        db.add(feedback)
        db.commit()
        
        # Adaptive search update logic.
        if not is_positive:
            # Record the demotion inside this session, before the correction is
            # indexed: the correction is a best-effort side effect that reaches
            # out to the vector store, and a failure there must not lose the
            # thing we can record reliably.
            record_negative_documents(db, document_ids)
            process_negative_feedback(document_ids, correction)
            
    finally:
        db.close()

def process_negative_feedback(document_ids: list, correction: str):
    """Index the user's correction.

    Demoting the documents that produced the wrong answer happens in
    :func:`save_feedback` via :func:`database.record_negative_documents`, and
    the demotion is applied at retrieval time by :mod:`rag`. This function is
    only the indexing half.
    """
    if correction:
        from rag import add_documents
        add_documents(
            texts=[f"Correction: {correction}"],
            metadatas=[{"source": "user_feedback", "type": "correction"}]
        )
