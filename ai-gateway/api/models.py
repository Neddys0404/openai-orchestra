"""Pydantic request models for the OpenAI‑compatible endpoints.

These models provide strict validation and type hints for the gateway’s
public API.  They are intentionally lightweight – only the fields that are
currently used by the implementation are included.  Additional fields can be
added later without breaking existing clients.
"""

from __future__ import annotations

from typing import List, Optional, Literal, Any

from pydantic import BaseModel, Field, field_validator, ConfigDict


class TextContentPart(BaseModel):
    model_config = ConfigDict(extra="allow")
    type: Literal["text"]
    text: str


class MediaUrl(BaseModel):
    model_config = ConfigDict(extra="allow")
    url: str


class ImageContentPart(BaseModel):
    model_config = ConfigDict(extra="allow")
    type: Literal["image_url"]
    image_url: MediaUrl


class VideoContentPart(BaseModel):
    model_config = ConfigDict(extra="allow")
    type: Literal["video_url"]
    video_url: MediaUrl


class AttachmentPart(BaseModel):
    model_config = ConfigDict(extra="allow")
    type: str

    @field_validator("type")
    @classmethod
    def other_type(cls, value):
        if value in {"text","image_url","video_url"}:
            raise ValueError("Invalid content part")
        return value


MessageContent = (
    str
    | list[TextContentPart | ImageContentPart | VideoContentPart | AttachmentPart]
    | None
)


class Message(BaseModel):
    model_config = ConfigDict(extra="allow")
    role: str = Field(..., description="The role of the message sender.")
    content: MessageContent = Field(
        None,
        description="Message content as plain text or OpenAI content parts.",
    )


class ChatCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="allow")
    model: Optional[str] = Field(None, description="Use 'auto' for Auto Compact Mode with optional reasoning layers, or select a model directly.")
    messages: List[Message] = Field(..., min_items=1)
    tools: list[Any] | None = None
    tool_choice: str | dict[str, Any] | None = None
    stream_options: dict[str, Any] | None = None
    parallel_tool_calls: bool | None = None
    response_format: dict[str, Any] | None = None
    stream: bool = False
    n: int | None = None
    temperature: float | None = None
    top_p: float | None = None
    max_tokens: int | None = None
    presence_penalty: float | None = None
    frequency_penalty: float | None = None

    # Gateway-only chat output preference.
    image_response_format: Literal["inline", "markdown", "url"] = "inline"

    # Optional image size
    size: str | None = None

    @field_validator("n")
    @classmethod
    def _positive_n(cls, v: int | None):
        if v is not None and v <= 0:
            raise ValueError("n must be positive")
        return v


class CompletionRequest(BaseModel):
    model_config = ConfigDict(extra="allow")
    model: str = Field(..., description="Explicit model name.")
    prompt: str = Field(..., min_length=1)
    temperature: float | None = None
    top_p: float | None = None
    max_tokens: int | None = None
    n: int = 1
    stream: bool = False

    @field_validator("n")
    @classmethod
    def _positive_n(cls, v: int | None):
        if v is not None and v <= 0:
            raise ValueError("n must be positive")
        return v


class ImageGenerationRequest(BaseModel):
    seed: int | None = Field(None, strict=True, ge=-1, le=2147483647)
    prompt: str = Field(..., min_length=1)
    n: int = 1
    size: str | None = None
    response_format: str = "b64_json"

    @field_validator("n")
    @classmethod
    def _image_n(cls, v: int):
        if v != 1:
            raise ValueError("Only n=1 is supported for image generation.")
        return v
