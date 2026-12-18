class ReunionError(Exception):
    """A user-facing error, with a French message that says what to do."""


class CutAnswerError(ReunionError):
    """The model hit its answer limit: this text failed, the next one may not."""
