"""Render the portfolio comparison plate for CORD-v2 sample ``test_0080``.

The source receipt stays under ``data/`` (gitignored); the rendered plate is the
small, attributed artifact committed for the README.
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/processed/test/images/test_0080.jpg"
OUTPUT = ROOT / "assets/baseline-vs-finetuned-test_0080.png"

CANVAS = (1800, 1000)
PAPER = "#F3F0E8"
INK = "#171A1D"
MUTED = "#696D70"
LINE = "#D8D3C8"
WHITE = "#FCFBF7"
ERROR = "#B83A3A"
SUCCESS = "#19715A"

FONT_DIR = ROOT / "assets/fonts"
DISPLAY = FONT_DIR / "BricolageGrotesque-Bold.ttf"
BODY = FONT_DIR / "BricolageGrotesque-Regular.ttf"
MONO = FONT_DIR / "GeistMono-Regular.ttf"
MONO_BOLD = FONT_DIR / "GeistMono-Bold.ttf"


def font(path: Path, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(path), size=size)


def label(draw: ImageDraw.ImageDraw, xy: tuple[int, int], text: str, color: str = MUTED) -> None:
    draw.text(xy, text.upper(), fill=color, font=font(MONO_BOLD, 18))


def rule(draw: ImageDraw.ImageDraw, x0: int, y: int, x1: int, color: str = LINE) -> None:
    draw.line((x0, y, x1, y), fill=color, width=2)


def card(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int], accent: str) -> None:
    draw.rounded_rectangle(box, radius=22, fill=WHITE, outline=LINE, width=2)
    draw.rounded_rectangle((box[0], box[1], box[2], box[1] + 9), radius=4, fill=accent)


def render() -> None:
    if not SOURCE.exists():
        raise FileNotFoundError(
            f"Missing {SOURCE}. Run the data preparation step before regenerating this asset."
        )

    canvas = Image.new("RGB", CANVAS, PAPER)
    draw = ImageDraw.Draw(canvas)

    label(draw, (80, 54), "Controlled comparison · CORD-v2 test split")
    draw.text((80, 83), "ONE RECEIPT. TWO OUTCOMES.", fill=INK, font=font(DISPLAY, 66))
    draw.text(
        (82, 158),
        "Qwen3-VL-8B · same prompt · greedy decoding",
        fill=MUTED,
        font=font(MONO, 21),
    )

    receipt_box = (80, 220, 520, 860)
    base_box = (560, 220, 1130, 860)
    tuned_box = (1170, 220, 1720, 860)
    card(draw, receipt_box, INK)
    card(draw, base_box, ERROR)
    card(draw, tuned_box, SUCCESS)

    label(draw, (112, 254), "Input · same for both models", INK)
    receipt = ImageOps.exif_transpose(Image.open(SOURCE)).convert("RGB")
    receipt.thumbnail((376, 548), Image.Resampling.LANCZOS)
    rx = receipt_box[0] + (receipt_box[2] - receipt_box[0] - receipt.width) // 2
    ry = 292
    canvas.paste(receipt, (rx, ry))
    draw.rectangle((rx - 1, ry - 1, rx + receipt.width, ry + receipt.height), outline=INK, width=2)

    label(draw, (596, 254), "Zero-shot baseline", ERROR)
    draw.text((596, 292), "Scaling lost", fill=INK, font=font(DISPLAY, 42))
    draw.text((596, 348), "25.000 → 25.0", fill=ERROR, font=font(MONO_BOLD, 38))
    draw.text((596, 400), "1,000× magnitude error", fill=MUTED, font=font(BODY, 25))
    rule(draw, 596, 456, 1094)
    label(draw, (596, 480), "Extracted structure")
    draw.text((596, 522), "Viet Milk Coffee +Ice +M", fill=INK, font=font(MONO, 23))
    draw.text((596, 570), "price", fill=MUTED, font=font(MONO, 20))
    draw.text((1000, 570), "25.0", anchor="ra", fill=ERROR, font=font(MONO_BOLD, 25))
    draw.text((596, 612), "subtotal", fill=MUTED, font=font(MONO, 20))
    draw.text((1000, 612), "25.0", anchor="ra", fill=ERROR, font=font(MONO_BOLD, 25))
    draw.text((596, 654), "total", fill=MUTED, font=font(MONO, 20))
    draw.text((1000, 654), "25.0", anchor="ra", fill=ERROR, font=font(MONO_BOLD, 25))
    rule(draw, 596, 710, 1094)
    label(draw, (596, 738), "Sample F1")
    draw.text((1094, 724), "0.125", anchor="ra", fill=ERROR, font=font(DISPLAY, 58))

    label(draw, (1206, 254), "QLoRA fine-tuned", SUCCESS)
    draw.text((1206, 292), "Structure preserved", fill=INK, font=font(DISPLAY, 42))
    draw.text((1206, 348), "25.000 → 25,000", fill=SUCCESS, font=font(MONO_BOLD, 34))
    draw.text((1206, 400), "Correct normalized amount", fill=MUTED, font=font(BODY, 25))
    rule(draw, 1206, 456, 1684)
    label(draw, (1206, 480), "Extracted structure")
    rows = [
        ("Viet Milk Coffee", "25,000"),
        ("+Ice", "null"),
        ("+M", "null"),
        ("subtotal", "25,000"),
        ("total", "25,000"),
    ]
    y = 522
    for name, value in rows:
        draw.text((1206, y), name, fill=INK if not name.startswith("+") else MUTED, font=font(MONO, 20))
        draw.text((1650, y), value, anchor="ra", fill=SUCCESS, font=font(MONO_BOLD, 21))
        y += 38
    rule(draw, 1206, 710, 1684)
    label(draw, (1206, 738), "Sample F1")
    draw.text((1684, 724), "1.000", anchor="ra", fill=SUCCESS, font=font(DISPLAY, 58))

    draw.text((80, 900), "FIELD MICRO-F1", fill=MUTED, font=font(MONO_BOLD, 18))
    draw.text((278, 887), "0.744", fill=INK, font=font(DISPLAY, 35))
    draw.text((392, 889), "→", fill=MUTED, font=font(BODY, 31))
    draw.text((442, 887), "0.930", fill=SUCCESS, font=font(DISPLAY, 35))
    draw.text(
        (1720, 906),
        "CORD-v2 test_0080 · CC BY 4.0 · values from committed evaluation outputs",
        anchor="ra",
        fill=MUTED,
        font=font(MONO, 15),
    )

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(OUTPUT, optimize=True)
    print(f"wrote {OUTPUT} ({OUTPUT.stat().st_size / 1024:.0f} KiB)")


if __name__ == "__main__":
    render()
