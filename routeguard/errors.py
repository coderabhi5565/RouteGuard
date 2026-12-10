"""OpenAI-shaped error responses for the HTTP layer."""

from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from routeguard.gateway import GatewayError


class ApiError(Exception):
    """An error the HTTP layer raises directly (auth, bad request body, rate limit)."""

    def __init__(
        self,
        status: int,
        message: str,
        type_: str,
        code: str,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.message = message
        self.type_ = type_
        self.code = code
        self.headers = headers


def openai_error(
    status: int,
    message: str,
    type_: str,
    code: str,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    body: dict[str, Any] = {"error": {"message": message, "type": type_, "code": code}}
    return JSONResponse(body, status_code=status, headers=headers)


def gateway_error_response(
    exc: GatewayError, headers: dict[str, str] | None = None
) -> JSONResponse:
    type_ = "invalid_request_error" if exc.status_code < 500 else "upstream_error"
    return openai_error(exc.status_code, exc.message, type_, exc.code, headers)


def install_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(ApiError)
    async def _api_error(request: Request, exc: ApiError) -> JSONResponse:
        return openai_error(exc.status, exc.message, exc.type_, exc.code, exc.headers)

    @app.exception_handler(GatewayError)
    async def _gateway_error(request: Request, exc: GatewayError) -> JSONResponse:
        return gateway_error_response(exc)
