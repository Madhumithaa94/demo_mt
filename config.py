from dataclasses import dataclass

@dataclass
class MTConfig:
    model_name: str = "facebook/nllb-200-distilled-600M"
    src_lang_en: str = "eng_Latn"
    tgt_lang_hi: str = "hin_Deva"
    max_tokens: int = 256
    device: str = "cpu"   # AMD / CPU safe
