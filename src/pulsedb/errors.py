from __future__ import annotations


class PulseError(Exception):
    """Base class for all errors raised on purpose."""

    code = "error"
    status = 400

    def __init__(self, message: str, code: str = "") -> None:
        super().__init__(message)
        if code:
            self.code = code


class InvalidName(PulseError):
    code = "invalid_name"


class InvalidSample(PulseError):
    code = "invalid_sample"


class OutOfOrder(PulseError):
    code = "out_of_order"
    status = 409


class SeriesLimit(PulseError):
    code = "series_limit"
    status = 429


class ParseError(PulseError):
    code = "parse_error"

    def __init__(self, message: str, pos: int = -1) -> None:
        super().__init__(message if pos < 0 else f"{message} (at {pos})")
        self.pos = pos


class QueryError(PulseError):
    code = "query_error"


class MethodNotAllowed(PulseError):
    code = "method_not_allowed"
    status = 405


class NotFound(PulseError):
    code = "not_found"
    status = 404


class CorruptLog(PulseError):
    code = "corrupt_log"
    status = 500
