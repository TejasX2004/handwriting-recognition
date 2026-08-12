from transformers import TrOCRProcessor, VisionEncoderDecoderModel
from PIL import Image
import torch


MODEL_NAME = "microsoft/trocr-base-handwritten"


class HandwritingOCR:

    def __init__(self):

        print("Loading TrOCR model...")

        self.processor = TrOCRProcessor.from_pretrained(
            MODEL_NAME
        )

        self.model = VisionEncoderDecoderModel.from_pretrained(
            MODEL_NAME
        )

        # Important generation settings
        self.model.config.decoder_start_token_id = (
            self.processor.tokenizer.cls_token_id
        )

        self.model.config.pad_token_id = (
            self.processor.tokenizer.pad_token_id
        )

        self.model.config.vocab_size = (
            self.model.config.decoder.vocab_size
        )

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.model.to(self.device)
        self.model.eval()

        print("Device:", self.device)

        print(
            "Decoder start:",
            self.model.config.decoder_start_token_id
        )

        print(
            "PAD:",
            self.model.config.pad_token_id
        )


    def predict(self, image):

        if not isinstance(image, Image.Image):
            image = Image.fromarray(image)

        image = image.convert("RGB")

        # TrOCR preprocessing
        pixel_values = self.processor(
            images=image,
            return_tensors="pt"
        ).pixel_values

        pixel_values = pixel_values.to(self.device)

        with torch.no_grad():

            generated_ids = self.model.generate(
                pixel_values,
                max_length=128,
                num_beams=4,
                early_stopping=True
            )

        text = self.processor.batch_decode(
            generated_ids,
            skip_special_tokens=True
        )[0]

        return text.strip()