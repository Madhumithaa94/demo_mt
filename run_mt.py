from mt_engine import SingleLaneMTEngine
from config import MTConfig


def main():
    mt_engine = SingleLaneMTEngine(MTConfig())

    stt_output = [
        "Hello everyone",
        "This system is working fine"
    ]

    translated = mt_engine.translate(stt_output)

    # Demo output
    for i, text in enumerate(translated, 1):
        print(f"{i}. {text}")


if __name__ == "__main__":
    main()
