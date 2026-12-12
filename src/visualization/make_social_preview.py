"""Build the 1280x640 GitHub social preview card.

The card is composed from `figures/07_trajectories_5mps.png` (four 5.0 m/s episodes)
plus the headline numbers, so it never drifts out of sync with the report.

    python src/visualization/make_social_preview.py
"""

import os

from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
W, H = 1280, 640
FONT_DIR = "C:/Windows/Fonts"
INK = (13, 17, 23)
MUTED = (87, 96, 106)
ACCENT_RED = (214, 40, 57)
ACCENT_BLUE = (27, 108, 168)
HAIRLINE = (208, 215, 222)


def font(name, size):
    return ImageFont.truetype(os.path.join(FONT_DIR, name), size)


def main():
    canvas = Image.new("RGB", (W, H), "white")
    draw = ImageDraw.Draw(canvas)

    f_eyebrow = font("consola.ttf", 17)
    f_title = font("seguisb.ttf", 58)
    f_sub = font("segoeui.ttf", 20)
    f_num = font("seguisb.ttf", 34)
    f_cap = font("segoeui.ttf", 15)
    f_small = font("consola.ttf", 14)

    # ---- header -----------------------------------------------------------
    draw.text((48, 34), "MUJOCO + PPO  ·  PURSUIT-EVASION  ·  20x20 m ARENA",
              font=f_eyebrow, fill=MUTED)

    title = "Dual-Car Pursuit"
    draw.text((46, 62), title, font=f_title, fill=INK)
    tw = draw.textlength(title, font=f_title)

    draw.text((48 + tw + 22, 96), "16 obstacles · 100 Hz · 33-dim obs",
              font=f_sub, fill=MUTED)

    draw.text((48, 140),
              "A red PPO pursuer hunts a scripted evader; the evader is then sped up",
              font=f_sub, fill=MUTED)
    draw.text((48, 166),
              "to the pursuer's own 5.0 m/s ceiling - with every failed idea kept on record.",
              font=f_sub, fill=MUTED)

    # ---- stat row ---------------------------------------------------------
    stats = [
        ("16.1 M", "curriculum steps", ACCENT_BLUE),
        ("3.3x", "evader speed-up", ACCENT_RED),
        ("72.8%", "success at 5.0 m/s", INK),
        ("9", "variant checkpoints", INK),
    ]
    x = 48
    for num, cap, colour in stats:
        draw.text((x, 210), num, font=f_num, fill=colour)
        draw.text((x, 252), cap, font=f_cap, fill=MUTED)
        x += 300

    draw.line([(48, 288), (W - 48, 288)], fill=HAIRLINE, width=2)

    # ---- episode strip ----------------------------------------------------
    strip = Image.open(os.path.join(ROOT, "figures", "07_trajectories_5mps.png")).convert("RGB")
    width = 1080
    height = round(strip.height * width / strip.width)
    strip = strip.resize((width, height), getattr(Image, "Resampling", Image).LANCZOS)
    top = 292
    left = (W - width) // 2
    canvas.paste(strip, (left, top))
    draw.rectangle([left, top, left + width - 1, top + height - 1], outline=HAIRLINE)

    y_cap = top + height + 12
    draw.text((left, y_cap),
              "red = learned policy, blue = scripted evader, 3 of 4 episodes caught at 5.0 m/s",
              font=f_small, fill=MUTED)
    right = "github.com/lionblaze-debug/mujoco-pursuit-evasion-ppo"
    draw.text((left + width - draw.textlength(right, font=f_small), y_cap),
              right, font=f_small, fill=MUTED)

    out = os.path.join(ROOT, "docs", "social_preview.png")
    canvas.save(out)
    print("wrote", out, canvas.size)


if __name__ == "__main__":
    main()
