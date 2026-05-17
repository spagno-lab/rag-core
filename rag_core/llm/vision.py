"""Vision-Language model analyzer for image-based analysis."""

from __future__ import annotations

import logging
import time

import httpx

logger = logging.getLogger(__name__)


class VisionAnalyzer:
    """Handles image analysis via a Vision-Language model.

    Uses the OpenAI-compatible chat/completions endpoint with
    multi-modal ``image_url`` content blocks (base64-encoded).
    """

    def __init__(self, base_url: str, model: str) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model

    async def analyze_image(
        self,
        image_base64: str,
        prompt: str = "Describe this image in detail.",
        mime_type: str = "image/jpeg",
    ) -> str:
        """Send an image to the VL model and return a text description."""
        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:{mime_type};base64,{image_base64}",
                            },
                        },
                    ],
                }
            ],
            "stream": False,
        }

        t0 = time.time()
        try:
            async with httpx.AsyncClient(timeout=180.0) as client:
                resp = await client.post(
                    f"{self.base_url}/v1/chat/completions",
                    json=payload,
                )
                resp.raise_for_status()
                data = resp.json()
                description = data["choices"][0]["message"]["content"]

            elapsed = round(time.time() - t0, 2)
            logger.info(
                "Vision analysis completed in %.2fs — %d chars",
                elapsed,
                len(description),
            )
            return description

        except httpx.HTTPStatusError as exc:
            logger.error(
                "Vision API HTTP error %d: %s",
                exc.response.status_code,
                exc.response.text[:200],
            )
            raise
        except Exception:
            logger.exception("Vision analysis failed after %.2fs", time.time() - t0)
            raise

    async def health_check(self) -> bool:
        """Return True if the vision model endpoint is reachable."""
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                resp = await client.get(f"{self.base_url}/v1/models")
                return resp.status_code == 200
        except Exception:
            return False
