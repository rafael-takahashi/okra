"""Generate synthetic game-style Japanese screenshots for OCR evaluation.

Writes PNGs plus a truth.json into samples/synthetic/. Real screenshots are
far more valuable -- drop them in samples/real/ with a matching .txt file.
"""

import json
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

OUT = Path(__file__).resolve().parent.parent / "samples" / "synthetic"
SANS = "/usr/share/fonts/noto-cjk/NotoSansCJK-Bold.ttc"
SERIF = "/usr/share/fonts/noto-cjk/NotoSerifCJK-Medium.ttc"
JP_INDEX = 0  # index of the JP face inside Noto CJK .ttc collections


def font(path, size):
    return ImageFont.truetype(path, size, index=JP_INDEX)


def noise_bg(w, h, seed):
    rnd = random.Random(seed)
    img = Image.new("RGB", (w, h))
    px = img.load()
    for y in range(h):
        for x in range(w):
            v = int(90 + 60 * ((x // 7 + y // 5) % 3) / 2) + rnd.randint(-30, 30)
            px[x, y] = (v, int(v * 0.8), int(v * 0.6))
    return img.filter(ImageFilter.GaussianBlur(1))


def dialogue_box(text, name="samples"):
    """White text with dark outline in a translucent box over a textured scene."""
    w, h = 760, 150
    img = noise_bg(w, h, 1)
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    ImageDraw.Draw(overlay).rounded_rectangle((8, 8, w - 8, h - 8), 16, fill=(10, 10, 40, 170))
    img = Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")
    d = ImageDraw.Draw(img)
    f = font(SANS, 30)
    for i, line in enumerate(text.split("\n")):
        d.text((32, 28 + i * 44), line, font=f, fill="white", stroke_width=2, stroke_fill="black")
    return img


def small_ui(text):
    w, h = 220, 28
    img = Image.new("RGB", (w, h), (40, 60, 90))
    ImageDraw.Draw(img).text((6, 4), text, font=font(SANS, 16), fill=(230, 230, 200))
    return img


def low_contrast(text):
    img = Image.new("RGB", (560, 70), (120, 110, 100))
    ImageDraw.Draw(img).text((16, 12), text, font=font(SERIF, 34), fill=(165, 150, 135))
    return img.filter(ImageFilter.GaussianBlur(0.6))


def shadow_on_bright(text):
    img = noise_bg(620, 80, 7).point(lambda v: min(255, v + 100))
    d = ImageDraw.Draw(img)
    f = font(SANS, 36)
    d.text((22, 18), text, font=f, fill=(0, 0, 0))
    d.text((18, 14), text, font=f, fill=(255, 220, 60))
    return img


def vertical(text):
    f = font(SERIF, 34)
    img = Image.new("RGB", (70, 44 * len(text) + 30), (245, 240, 225))
    d = ImageDraw.Draw(img)
    for i, ch in enumerate(text):
        d.text((18, 14 + i * 44), ch, font=f, fill=(20, 20, 20))
    return img


def downscaled(text):
    """Simulates a low-res game upscaled by the compositor."""
    img = dialogue_box(text)
    small = img.resize((img.width // 2, img.height // 2), Image.BILINEAR)
    return small.resize(img.size, Image.NEAREST)


CASES = [
    ("dialogue_2line", dialogue_box, "勇者よ、よくぞ来た。\nこの剣を持って魔王を倒すのだ！"),
    ("dialogue_1line", dialogue_box, "宿屋に泊まりますか？"),
    ("small_ui", small_ui, "HP回復アイテム×3"),
    ("low_contrast", low_contrast, "扉は固く閉ざされている。"),
    ("shadow_bright", shadow_on_bright, "ステージクリア！ボーナス獲得"),
    ("vertical", vertical, "吾輩は猫である"),
    ("pixelated", downscaled, "おい、そこのお前！\n何をしている？"),
    ("mixed_latin", dialogue_box, "LV5に上がった！\nMPが10増えた。"),
]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    truth = {}
    for name, fn, text in CASES:
        fn(text).save(OUT / f"{name}.png")
        truth[name] = text.replace("\n", "")
    (OUT / "truth.json").write_text(json.dumps(truth, ensure_ascii=False, indent=2))
    print(f"wrote {len(CASES)} samples to {OUT}")


if __name__ == "__main__":
    main()
