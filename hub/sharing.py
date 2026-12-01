"""Rasterize the workbench logo and generate share cards for individual URLs."""

import io
import json
import re
import subprocess
from PIL import Image, ImageDraw, ImageFont


class ShareCards:
    def __init__(self, directory, output, logo):
        self.output = output / "hub-assets" / "share"
        self.output.mkdir(parents=True)
        svg = logo.replace("<svg ", '<svg xmlns="http://www.w3.org/2000/svg" ', 1)
        svg = svg.replace("currentColor", "#252722")
        (output / "hub-assets" / "mark.svg").write_text(svg)
        (output / "hub-assets" / "mark-white.svg").write_text(svg.replace("#252722", "#ffffff"))
        evidence = json.loads((output / "math-results.json").read_bytes())
        self.math_items = evidence["arms"]["baseline"]["items"]
        buffer = subprocess.check_output(["rsvg-convert", "-w", "104", "-h", "104"], input=svg.encode())
        self.logo = Image.open(io.BytesIO(buffer)).convert("RGBA")
        self.regular = str(directory / "schibsted-grotesk-regular.ttf")
        self.bold = str(directory / "schibsted-grotesk-extrabold.ttf")

    def make(self, slug, title, subject, subtitle):
        image = Image.new("RGB", (1200, 630), "#f7f7f4")
        draw = ImageDraw.Draw(image)
        ink = "#252722"
        image.paste(self.logo, (64, 48), self.logo)
        draw.text((185, 71), "Weight Space Lab", font=ImageFont.truetype(self.bold, 36), fill=ink)
        draw.line((72, 178, 1128, 178), fill="#bbc5ba", width=2)
        draw.text((72, 213), subject, font=ImageFont.truetype(self.regular, 29), fill="#28573f")
        show_matrix = slug in {"home", "research-weight-space-editing", "notes-math-500-changed-answers"}
        width = 650 if show_matrix else 1040
        for size in (76, 66, 56, 48):
            font = ImageFont.truetype(self.bold, size)
            lines = [""]
            for word in title.split():
                proposed = (lines[-1] + " " + word).strip()
                if draw.textlength(proposed, font=font) > width and lines[-1]:
                    lines.append(word)
                else:
                    lines[-1] = proposed
            if len(lines) <= 3:
                break
        draw.multiline_text((68, 270), "\n".join(lines), font=font, fill=ink, spacing=2)
        if show_matrix:
            draw.rectangle((797, 280, 1129, 497), fill="#21372b")
            for i, row in enumerate(self.math_items):
                x, y = 814 + 12 * (i % 25), 298 + 8 * (i // 25)
                draw.rectangle((x, y, x + 9, y + 5), fill="#b8f6c4" if row["correct"] else "#51685c")
            draw.text((815, 464), "MATH-500 · pristine arm", font=ImageFont.truetype(self.regular, 18), fill="#f7f7f4")
        caption = subtitle or "Independent research collective"
        small = ImageFont.truetype(self.regular, 26)
        while draw.textlength(caption, font=small) > 1050:
            caption = caption.rsplit(" ", 1)[0].rstrip("…") + "…"
        draw.text((72, 550), caption, font=small, fill=ink)
        name = re.sub(r"[^a-z0-9-]", "-", slug) + ".png"
        image.save(self.output / name, optimize=True)
        return "hub-assets/share/" + name
