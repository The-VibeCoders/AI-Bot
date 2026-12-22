import unittest
from unittest.mock import MagicMock, patch

from app.services.image_service import ImageService


def _make_fake_pipe():
    pipe = MagicMock()
    pipe.text_encoder.config.num_hidden_layers = 12
    pipe.to.return_value = pipe
    return pipe


class TestImageServiceOptimization(unittest.TestCase):
    def test_vram_based_max_edit_size_and_offload(self):
        svc = ImageService.__new__(ImageService)

        svc.device = "cpu"
        svc.vram_gb = 0.0
        self.assertEqual(svc._get_max_edit_size(), 512)
        self.assertFalse(svc._use_cpu_offload())

        svc.device = "cuda"
        svc.vram_gb = 3.7
        self.assertEqual(svc._get_max_edit_size(), 512)
        self.assertTrue(svc._use_cpu_offload())

        svc.vram_gb = 6.0
        self.assertEqual(svc._get_max_edit_size(), 768)
        self.assertFalse(svc._use_cpu_offload())

        svc.vram_gb = 12.0
        self.assertEqual(svc._get_max_edit_size(), 1024)
        self.assertFalse(svc._use_cpu_offload())

    def test_img2img_reuses_loaded_pipeline_and_preserves_cpu_offload(self):
        svc = ImageService.__new__(ImageService)
        svc.sd_pipeline = None
        svc.sd_img2img_pipeline = None
        svc.sd_model_loaded = None
        svc.device = "cuda"
        svc.torch_dtype = "fp16"
        svc.vram_gb = 3.7
        svc._using_cpu_offload = False

        fake_pipe = _make_fake_pipe()
        fake_img2img = MagicMock()

        with (
            patch("app.services.image_service.StableDiffusionPipeline.from_pretrained", return_value=fake_pipe) as from_pretrained,
            patch("app.services.image_service.StableDiffusionImg2ImgPipeline", return_value=fake_img2img) as img2img_cls,
            patch("app.services.image_service.DPMSolverMultistepScheduler.from_config", return_value=MagicMock()),
        ):
            svc._ensure_pipeline()
            fake_pipe.enable_model_cpu_offload.assert_called_once()
            self.assertTrue(svc._using_cpu_offload)

            # Switching to img2img must NOT reload from_pretrained or call .to("cuda")
            svc._ensure_img2img_pipeline()
            from_pretrained.assert_called_once()
            img2img_cls.assert_called_once()
            fake_img2img.to.assert_not_called()
            self.assertIs(svc.sd_img2img_pipeline, fake_img2img)

    def test_high_vram_moves_pipeline_to_cuda(self):
        svc = ImageService.__new__(ImageService)
        svc.sd_pipeline = None
        svc.sd_img2img_pipeline = None
        svc.sd_model_loaded = None
        svc.device = "cuda"
        svc.torch_dtype = "fp16"
        svc.vram_gb = 12.0
        svc._using_cpu_offload = False

        fake_pipe = _make_fake_pipe()
        fake_img2img = MagicMock()
        fake_img2img.to.return_value = fake_img2img

        with (
            patch("app.services.image_service.StableDiffusionPipeline.from_pretrained", return_value=fake_pipe),
            patch("app.services.image_service.StableDiffusionImg2ImgPipeline", return_value=fake_img2img),
            patch("app.services.image_service.DPMSolverMultistepScheduler.from_config", return_value=MagicMock()),
        ):
            svc._ensure_img2img_pipeline()
            fake_pipe.enable_model_cpu_offload.assert_not_called()
            fake_pipe.to.assert_called_once_with("cuda")
            fake_img2img.to.assert_called_once_with("cuda")


if __name__ == "__main__":
    unittest.main()
