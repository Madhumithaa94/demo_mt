import time
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from typing import List

from config import MTConfig
from language_utils import detect_language, validate_input
from logger_config import setup_logger


class SingleLaneMTEngine:
    """
    Single-lane MT Engine
    Input  : List[str] from STT
    Output : List[str] translated text
    """

    def __init__(self, config: MTConfig):
        self.config = config
        self.logger = setup_logger("MT_ENGINE")

        self.logger.info("Initializing MT Engine")
        self.logger.info(f"Model: {config.model_name}")

        self.tokenizer = AutoTokenizer.from_pretrained(config.model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(config.model_name)

        self.device = torch.device(config.device)
        self.model.to(self.device)

        self.logger.info("MT Engine initialized successfully")

    def translate(self, stt_texts: List[str]) -> List[str]:
        validate_input(stt_texts)

        self.logger.info(f"Received {len(stt_texts)} STT segments")

        source_lang = detect_language(stt_texts[0])
        self.logger.info(f"Detected source language: {source_lang}")

        if source_lang == "en":
            src_lang = self.config.src_lang_en
            tgt_lang = self.config.tgt_lang_hi
        else:
            src_lang = self.config.tgt_lang_hi
            tgt_lang = self.config.src_lang_en

        self.tokenizer.src_lang = src_lang

        start_time = time.time()

        inputs = self.tokenizer(
            stt_texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.config.max_tokens
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                forced_bos_token_id=self.tokenizer.convert_tokens_to_ids(tgt_lang),
                max_length=self.config.max_tokens
            )

        translations = self.tokenizer.batch_decode(
            outputs,
            skip_special_tokens=True
        )

        latency_ms = int((time.time() - start_time) * 1000)

        self.logger.info(
            f"Translation done | {source_lang} -> "
            f"{'hi' if source_lang == 'en' else 'en'} | "
            f"Latency: {latency_ms} ms"
        )

        return translations
