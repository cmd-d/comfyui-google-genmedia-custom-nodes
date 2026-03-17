# Copyright 2025 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# This is a preview version of Imagen4 custom node

import base64
from io import BytesIO
from typing import List, Optional

import torch
from google import genai
from google.api_core.gapic_v1.client_info import ClientInfo
from google.cloud import aiplatform
from PIL import Image

from . import utils
from .base import VertexAIClient
from .constants import (
    IMAGEN4_UPSCALE_MODEL_ID,
    IMAGEN4_USER_AGENT,
    Imagen4Model,
    Imagen4UpscaleFactor,
)
from .custom_exceptions import APIExecutionError, APIInputError, ConfigurationError
from .logger import get_node_logger
from .retry import api_error_retry

logger = get_node_logger(__name__)


class Imagen4API(VertexAIClient):
    """
    A class to interact with the Imagen API for image generation.
    """

    def __init__(self, project_id: Optional[str] = None, region: Optional[str] = None):
        """
        Initializes the Imagen4API client.

        Args:
            project_id: The GCP project ID. If None, it will be retrieved from GCP metadata.
            region: The GCP region. If None, it will be retrieved from GCP metadata.

        Raises:
            ConfigurationError: If GCP Project or region cannot be determined or client initialization fails.
        """
        super().__init__(
            gcp_project_id=project_id, gcp_region=region, user_agent=IMAGEN4_USER_AGENT
        )
        self.prediction_client = None
        self.upscale_model_endpoint = None

    def generate_image_from_text(
        self,
        model: str,
        prompt: str,
        person_generation: str,
        aspect_ratio: str,
        number_of_images: int,
        negative_prompt: str,
        seed: Optional[int],
        enhance_prompt: bool,
        add_watermark: bool,
        output_image_type: str,
        safety_filter_level: str,
    ) -> List[Image.Image]:
        """
        Generate image from text prompt using Imagen4.

        Args:
            model: Imagen4 model it. There are three as of Jul 1, 2025.
            prompt: The text prompt for image generation.
            person_generation: Controls whether the model can generate people.
            aspect_ratio: The desired aspect ratio of the images.
            number_of_images: The number of images to generate (1-4).
            negative_prompt: A prompt to guide the model to avoid generating certain things.
            seed: Optional. A seed for reproducible image generation.
            enhance_prompt: Whether to enhance the prompt automatically.
            add_watermark: Whether to add a watermark to the generated images.
            output_image_type: The desired output image format (PNG or JPEG).
            safety_filter_level: The safety filter strictness.

        Returns:
            A list of PIL Image objects. Returns an empty list on failure.

        Raises:
            APIInputError: If parameters are invalid.
            APIExecutionError: If the API call fails due to quota, permissions, or server issues.
        """
        if not (1 <= number_of_images <= 4):
            raise APIInputError(
                f"number_of_images must be between 1 and 4, but got {number_of_images}."
            )
        if seed and add_watermark:
            raise APIInputError("Seed is not supported when add_watermark is enabled.")

        output_image_type = output_image_type.upper()
        if output_image_type == "PNG":
            output_mime_type = "image/png"
        elif output_image_type == "JPEG":
            output_mime_type = "image/jpeg"
        else:
            raise APIInputError(f"Unsupported image format: {output_image_type}")

        model = Imagen4Model[model]
        if model == Imagen4Model.IMAGEN_4_ULTRA_PREVIEW and number_of_images > 1:
            raise APIInputError("Ultra model only generates one image at a time.")

        return utils.generate_image_from_text(
            client=self.client,
            model=model,
            prompt=prompt,
            person_generation=person_generation,
            aspect_ratio=aspect_ratio,
            number_of_images=number_of_images,
            negative_prompt=negative_prompt,
            seed=seed,
            enhance_prompt=enhance_prompt,
            add_watermark=add_watermark,
            output_image_type=output_mime_type,
            safety_filter_level=safety_filter_level,
        )

    def _ensure_upscale_prediction_client(self) -> None:
        """Initializes the Vertex AI prediction client used by Imagen4 upscale."""
        if self.prediction_client is not None and self.upscale_model_endpoint is not None:
            return

        try:
            aiplatform.init(project=self.project_id, location=self.region)
            api_regional_endpoint = f"{self.region}-aiplatform.googleapis.com"
            client_options = {"api_endpoint": api_regional_endpoint}
            client_info = ClientInfo(user_agent=IMAGEN4_USER_AGENT)
            self.prediction_client = aiplatform.gapic.PredictionServiceClient(
                client_options=client_options,
                client_info=client_info,
            )
            self.upscale_model_endpoint = (
                f"projects/{self.project_id}/locations/{self.region}/publishers/google/models/"
                f"{IMAGEN4_UPSCALE_MODEL_ID}"
            )
        except Exception as e:
            raise ConfigurationError(
                f"Failed to initialize Prediction client for Imagen4 upscale: {e}"
            ) from e

    @api_error_retry
    def upscale_image(
        self,
        image: torch.Tensor,
        prompt: str,
        upscale_factor: str,
        image_format: str,
        output_image_type: str,
        compression_quality: int,
        model: str = IMAGEN4_UPSCALE_MODEL_ID,
    ) -> List[Image.Image]:
        """
        Upscales a single image with Imagen 4 upscale using the Vertex AI predict API.

        Args:
            image: A single ComfyUI image tensor with shape (1, H, W, C).
            prompt: Prompt sent alongside the upscale request.
            upscale_factor: Upscale factor, one of x2, x3 or x4.
            image_format: Encoding format used to upload the tensor (PNG or JPEG).
            output_image_type: Desired output format (PNG or JPEG).
            compression_quality: JPEG quality, from 0 to 100.
            model: Model identifier used by the retry decorator.

        Returns:
            A list containing the upscaled PIL image.

        Raises:
            APIInputError: If inputs are invalid.
            APIExecutionError: If the API response is malformed or empty.
        """
        if image is None or image.numel() == 0:
            raise APIInputError("A valid non-empty image input is required for upscale.")

        if image.ndim != 4 or image.shape[0] != 1:
            raise APIInputError(
                "Imagen4 upscale expects a single IMAGE tensor with shape (1, H, W, C)."
            )

        if compression_quality < 0 or compression_quality > 100:
            raise APIInputError("compression_quality must be between 0 and 100.")

        if upscale_factor not in {factor.value for factor in Imagen4UpscaleFactor}:
            raise APIInputError(
                f"Unsupported upscale factor '{upscale_factor}'. Use x2, x3 or x4."
            )

        image_format = image_format.upper()
        if image_format not in {"PNG", "JPEG"}:
            raise APIInputError(f"Unsupported upload image format: {image_format}")

        output_image_type = output_image_type.upper()
        if output_image_type == "PNG":
            output_mime_type = "image/png"
        elif output_image_type == "JPEG":
            output_mime_type = "image/jpeg"
        else:
            raise APIInputError(f"Unsupported image format: {output_image_type}")

        prompt = prompt.strip() if prompt and prompt.strip() else "Upscale the image"

        self._ensure_upscale_prediction_client()

        input_quality = compression_quality if image_format == "JPEG" else None
        image_base64 = utils.tensor_to_pil_to_base64(
            image, image_format, quality=input_quality
        )

        instances = [
            {
                "prompt": prompt,
                "image": {"bytesBase64Encoded": image_base64},
            }
        ]
        parameters = {
            "mode": "upscale",
            "outputOptions": {
                "mimeType": output_mime_type,
            },
            "upscaleConfig": {
                "upscaleFactor": upscale_factor,
            },
        }
        if output_image_type == "JPEG":
            parameters["outputOptions"]["compressionQuality"] = compression_quality

        logger.info(
            "Sending request to Imagen4 upscale API with factor %s and output %s",
            upscale_factor,
            output_image_type,
        )
        response = self.prediction_client.predict(
            endpoint=self.upscale_model_endpoint,
            instances=instances,
            parameters=parameters,
        )

        if not response.predictions:
            raise APIExecutionError(
                "Imagen4 upscale failed or returned no predictions."
            )

        generated_pil_images: List[Image.Image] = []
        for index, prediction in enumerate(response.predictions):
            try:
                image_bytes_base64 = prediction["bytesBase64Encoded"]
            except Exception:
                logger.warning(
                    "Imagen4 upscale response for item %s did not contain image bytes.",
                    index + 1,
                )
                continue

            image_bytes = base64.b64decode(image_bytes_base64)
            pil_image = Image.open(BytesIO(image_bytes))
            generated_pil_images.append(pil_image)

        if not generated_pil_images:
            raise APIExecutionError(
                "Imagen4 upscale completed but returned no decodable image bytes."
            )

        return generated_pil_images
