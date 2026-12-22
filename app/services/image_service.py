import os
import time
import uuid
import torch
import gc
import random
from PIL import PngImagePlugin
from diffusers import StableDiffusionPipeline, StableDiffusionImg2ImgPipeline, DPMSolverMultistepScheduler
from app.core.config import SD_MODEL_ID, IMAGES_DIR


class ImageService:
    def __init__(self):
        self.sd_pipeline = None
        self.sd_img2img_pipeline = None
        self.sd_model_loaded = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.torch_dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.vram_gb = self._detect_vram_gb()
        self._using_cpu_offload = False

    def _detect_vram_gb(self) -> float:
        if self.device != "cuda":
            return 0.0
        try:
            props = torch.cuda.get_device_properties(0)
            return props.total_memory / (1024 ** 3)
        except Exception:
            return 0.0

    def _get_max_edit_size(self) -> int:
        if self.device != "cuda":
            return 512
        if self.vram_gb and self.vram_gb < 4.5:
            return 512
        if self.vram_gb and self.vram_gb < 8.0:
            return 768
        return 1024

    def _use_cpu_offload(self) -> bool:
        return self.device == "cuda" and 0.0 < self.vram_gb < 6.0

    def _ensure_pipeline(self):
        """Load SD pipeline once and reuse it for both draw() and edit_image()."""
        if self.sd_model_loaded == SD_MODEL_ID and self.sd_pipeline is not None:
            return

        self.unload()
        pipe = StableDiffusionPipeline.from_pretrained(
            SD_MODEL_ID,
            torch_dtype=self.torch_dtype,
            safety_checker=None,
        )
        pipe.enable_attention_slicing(slice_size="auto")
        pipe.vae.enable_tiling()
        pipe.vae.enable_slicing()

        if self.device == "cuda":
            try:
                pipe.enable_xformers_memory_efficient_attention()
            except Exception:
                pass

        pipe.scheduler = DPMSolverMultistepScheduler.from_config(
            pipe.scheduler.config,
            algorithm_type="dpmsolver++",
            use_karras_sigmas=True,
        )
        target = max(1, pipe.text_encoder.config.num_hidden_layers - 1)
        pipe.text_encoder.config.num_hidden_layers = target

        if self._use_cpu_offload():
            pipe.enable_model_cpu_offload()
            self._using_cpu_offload = True
        else:
            pipe = pipe.to(self.device)
            self._using_cpu_offload = False

        self.sd_pipeline = pipe
        self.sd_img2img_pipeline = None
        self.sd_model_loaded = SD_MODEL_ID

    def _ensure_img2img_pipeline(self):
        """Wrap the already-loaded SD pipeline for img2img without reloading weights."""
        self._ensure_pipeline()
        if self.sd_img2img_pipeline is not None:
            return

        pipe = StableDiffusionImg2ImgPipeline(
            vae=self.sd_pipeline.vae,
            text_encoder=self.sd_pipeline.text_encoder,
            tokenizer=self.sd_pipeline.tokenizer,
            unet=self.sd_pipeline.unet,
            scheduler=self.sd_pipeline.scheduler,
            safety_checker=None,
            feature_extractor=self.sd_pipeline.feature_extractor,
        )
        if not self._using_cpu_offload:
            pipe = pipe.to(self.device)
        self.sd_img2img_pipeline = pipe

    def unload(self):
        if self.sd_pipeline is not None:
            try:
                self.sd_pipeline.to("cpu")
            except Exception:
                pass
            self.sd_pipeline = None
        if self.sd_img2img_pipeline is not None:
            try:
                self.sd_img2img_pipeline.to("cpu")
            except Exception:
                pass
            self.sd_img2img_pipeline = None
        self.sd_model_loaded = None
        self._using_cpu_offload = False
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def draw(self, prompt: str, seed_override: int | None = None) -> tuple[str, str | None]:
        prompt = prompt.strip()
        if not prompt:
            return "[ERROR] Please provide a valid prompt.", None

        QUALITY = "masterpiece, best quality, ultra-detailed, photorealistic, 8k uhd, "
        NEG = "cgi, 3d, sketch, cartoon, anime, text, worst quality, low quality, ugly, duplicate, morbid, mutilated, poorly drawn, deformed, blurry, bad anatomy, extra limbs, disfigured"
        enriched = QUALITY + prompt

        try:
            self._ensure_pipeline()

            seed = (int(seed_override) % (2 ** 32)) if seed_override is not None else random.randint(0, 2 ** 32 - 1)
            generator = torch.Generator(device=self.device).manual_seed(seed)
            result = self.sd_pipeline(
                prompt=enriched,
                negative_prompt=NEG,
                num_inference_steps=20,
                guidance_scale=7.5,
                width=512,
                height=512,
                generator=generator,
            )

            filename = f"gen_{int(time.time())}_{uuid.uuid4().hex[:6]}.png"
            os.makedirs(IMAGES_DIR, exist_ok=True)
            file_path = os.path.join(IMAGES_DIR, filename)

            meta = PngImagePlugin.PngInfo()
            meta.add_text("prompt", enriched)
            meta.add_text("seed", str(seed))
            meta.add_text("model", SD_MODEL_ID)
            result.images[0].save(file_path, pnginfo=meta)

            return f"🎨 Saved '{filename}'\nSeed: {seed} | 512x512", filename
        except Exception as e:
            self.unload()
            return f"[ERROR] Image Generation Error: {e}", None

    def edit_image(self, image_path: str, prompt: str, strength: float = 0.55, seed_override: int | None = None, high_quality: bool = True) -> tuple[str, str | None]:
        """Edit an existing image using Stable Diffusion with your text prompt.

        Args:
            image_path: Path to the uploaded image
            prompt: Your editing prompt describing what to change (e.g., "person drinking coffee")
            strength: How much to transform (0.1=subtle, 0.8=drastic). Default 0.55 for consistency
            seed_override: Optional seed for reproducibility
            high_quality: Use higher resolution and steps for better quality
        """
        prompt = prompt.strip()
        if not prompt:
            return "[ERROR] Please provide a valid prompt.", None

        if not os.path.exists(image_path):
            return "[ERROR] Image file not found.", None

        try:
            from PIL import Image as PILImage, ImageEnhance
            init_image = PILImage.open(image_path).convert("RGB")

            # Resize based on available VRAM while maintaining aspect ratio
            max_size = self._get_max_edit_size()
            if max(init_image.size) > max_size:
                init_image.thumbnail((max_size, max_size), PILImage.LANCZOS)

            # Ensure dimensions are multiples of 8 (SD requirement)
            w, h = init_image.size
            new_w, new_h = (w // 8) * 8, (h // 8) * 8
            if new_w != w or new_h != h:
                init_image = init_image.resize((new_w, new_h), PILImage.LANCZOS)

            # Pre-process for better consistency
            enhancer = ImageEnhance.Contrast(init_image)
            init_image = enhancer.enhance(1.05)

            # Build comprehensive prompt for better context understanding
            QUALITY = "masterpiece, best quality, ultra-detailed, photorealistic, sharp focus, "
            STYLE = "professional photography, natural lighting, "
            SUBJECT = ""

            prompt_lower = prompt.lower()

            if any(word in prompt_lower for word in ['person', 'man', 'woman', 'girl', 'boy', 'human', 'face', 'portrait', 'selfie', 'drinking', 'eating', 'holding', 'wearing', 'sitting', 'standing', 'walking', 'smiling', 'looking', 'staring']):
                SUBJECT = "person, "
            elif any(word in prompt_lower for word in ['background', 'sky', 'scene', 'landscape', 'room', 'building', 'outdoor', 'indoor', 'beach', 'city', 'forest']):
                SUBJECT = "scene, "
            elif any(word in prompt_lower for word in ['car', 'dog', 'cat', 'object', 'flower', 'tree']):
                SUBJECT = "object, "

            ACTION = ""
            if 'drinking' in prompt_lower or 'coffee' in prompt_lower:
                ACTION = "holding a coffee cup, taking a sip of coffee, "
            if 'eating' in prompt_lower or 'food' in prompt_lower:
                ACTION += "eating food, "
            if 'smiling' in prompt_lower:
                ACTION += "smiling, happy expression, "
            if 'wearing' in prompt_lower:
                ACTION += "wearing "
                for word in prompt.split():
                    if word not in ['wearing', 'is', 'a', 'the', 'and', 'with']:
                        ACTION += word + " "
                ACTION += ", "

            enriched = QUALITY + STYLE + SUBJECT + ACTION + prompt

            NEG = "cgi, 3d, cartoon, anime, sketch, painting, illustration, art, "
            NEG += "text, watermark, logo, signature, cropped, out of frame, "
            NEG += "worst quality, low quality, blurry, bad anatomy, deformed, "
            NEG += "extra limbs, disfigured, poorly drawn face, distorted face, "
            NEG += "noise, artifacts, jpeg artifacts, oversaturated, washed out"

            self._ensure_img2img_pipeline()

            seed = (int(seed_override) % (2 ** 32)) if seed_override is not None else random.randint(0, 2 ** 32 - 1)
            generator = torch.Generator(device=self.device).manual_seed(seed)

            num_steps = 35 if high_quality else 25
            guidance_scale = 7.5

            result = self.sd_img2img_pipeline(
                prompt=enriched,
                negative_prompt=NEG,
                image=init_image,
                strength=strength,
                guidance_scale=guidance_scale,
                num_inference_steps=num_steps,
                generator=generator,
            )

            output_image = result.images[0]

            enhancer = ImageEnhance.Sharpness(output_image)
            output_image = enhancer.enhance(1.1)

            filename = f"edit_{int(time.time())}_{uuid.uuid4().hex[:6]}.png"
            os.makedirs(IMAGES_DIR, exist_ok=True)
            file_path = os.path.join(IMAGES_DIR, filename)

            meta = PngImagePlugin.PngInfo()
            meta.add_text("prompt", enriched)
            meta.add_text("user_prompt", prompt)
            meta.add_text("seed", str(seed))
            meta.add_text("model", SD_MODEL_ID)
            meta.add_text("original", image_path)
            meta.add_text("strength", str(strength))
            meta.add_text("steps", str(num_steps))
            output_image.save(file_path, pnginfo=meta, optimize=True)

            return f"✏️ Edited '{filename}'\nPrompt: {enriched}\nSeed: {seed} | {output_image.size[0]}x{output_image.size[1]}", filename
        except Exception as e:
            self.unload()
            return f"[ERROR] Image Edit Error: {e}", None
