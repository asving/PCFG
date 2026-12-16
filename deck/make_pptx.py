"""deck.pdf -> deck.pptx, with the two movies as animated GIFs (they play in PowerPoint, Keynote and Google Slides).

  cd PCFG/deck && .venv-pptx/bin/python make_pptx.py      (needs tectonic, swift, and the frames from movie.py)

Every slide is a 3x render of the PDF page. To place each movie exactly, a second build replaces each
\\animategraphics by a magenta box of the same size; the box's pixels give the GIF's position on that page.
"""
import os, re, subprocess, shutil
import numpy as np
from PIL import Image
from pptx import Presentation
from pptx.util import Emu

B = "build-pptx"
os.makedirs(B, exist_ok=True)
SCALE = 3.0
PDFPNG = "/Users/asvin/astera-claude/scratch/reading/pdfpng.swift"

# 1. GIFs from the frames, at full resolution
for name in ["typed", "hidden"]:
    fr = sorted((f for f in os.listdir(f"movie_{name}") if f.endswith(".png")), key=lambda f: int(re.findall(r"\d+", f)[0]))
    ims = [Image.open(f"movie_{name}/{f}").convert("RGB") for f in fr]
    pal = ims[len(ims) // 2].quantize(colors=255, method=Image.Quantize.MEDIANCUT)
    p = pal.getpalette()[:768]                                  # make the lightest entry pure white (no grey cast)
    j = max(range(len(p) // 3), key=lambda i: sum(p[3 * i:3 * i + 3]))
    p[3 * j:3 * j + 3] = [255, 255, 255]
    pal.putpalette(p)
    q = [im.quantize(palette=pal, dither=Image.Dither.NONE) for im in ims]
    for im in q:                                                # near-white entries -> white
        p = im.getpalette()
        im.putpalette([255 if all(c >= 248 for c in p[i - i % 3:i - i % 3 + 3]) else v for i, v in enumerate(p)])
    q[0].save(f"{B}/movie_{name}.gif", save_all=True, append_images=q[1:], duration=[1500] + [700] * (len(q) - 2) + [2500], loop=0)

# 2. the marked build
tex = open("deck.tex").read()
Image.new("RGB", (16, 16), (255, 0, 255)).save(f"{B}/magenta.png")
def box(m):
    opts = [o for o in m.group(1).split(",") if "=" in o]
    w, h = Image.open(f"movie_{m.group(2)}/f-0.png").size        # the box keeps the frames' aspect
    o = opts[0]
    key, val = o.split("=")
    num = re.match(r"([\d.]*)(\\\w+)", val)
    f = float(num.group(1) or 1)
    other = f"height={f * h / w:.4f}{num.group(2)}" if key == "width" else f"width={f * w / h:.4f}{num.group(2)}"
    return r"\includegraphics[" + o + "," + other + ",keepaspectratio=false]{" + B + "/magenta.png}"


marked = re.sub(r"\\animategraphics\[([^\]]*)\]\{\d+\}\{movie_(\w+)/f-\}\{\d+\}\{\d+\}", box, tex)
open("deck_marked.tex", "w").write(marked)
subprocess.run(["tectonic", "deck_marked.tex"], check=True, capture_output=True)
open("deck_plain.tex", "w").write(tex.replace("autoplay,loop,controls,", ""))      # no player buttons under the GIF
subprocess.run(["tectonic", "deck_plain.tex"], check=True, capture_output=True)
for d, pdf in [("pages", "deck_plain.pdf"), ("marked", "deck_marked.pdf")]:
    shutil.rmtree(f"{B}/{d}", ignore_errors=True)
    os.makedirs(f"{B}/{d}")
    subprocess.run(["swift", PDFPNG, pdf, f"{B}/{d}", str(SCALE)], check=True, capture_output=True)
for f in ["deck_marked.tex", "deck_marked.pdf", "deck_plain.tex", "deck_plain.pdf"]:
    os.remove(f)

# 3. the presentation
pages = sorted(f for f in os.listdir(f"{B}/pages") if f.startswith("p"))
prs = Presentation()
w0, h0 = Image.open(f"{B}/pages/{pages[0]}").size
prs.slide_width, prs.slide_height = Emu(12192000), Emu(int(12192000 * h0 / w0))
k = prs.slide_width / w0
movies = iter(["typed", "hidden"])
for f in pages:
    s = prs.slides.add_slide(prs.slide_layouts[6])
    s.shapes.add_picture(f"{B}/pages/{f}", 0, 0, prs.slide_width, prs.slide_height)
    a = np.asarray(Image.open(f"{B}/marked/{f}").convert("RGB")).astype(int)
    m = (a[..., 0] > 240) & (a[..., 1] < 20) & (a[..., 2] > 240)
    if m.sum() > 1000:
        ys, xs = np.nonzero(m)
        name = next(movies)
        x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
        gw, gh = Image.open(f"{B}/movie_{name}.gif").size
        # keep the GIF's aspect inside the box, centred
        bw, bh = x1 - x0, y1 - y0
        sc = min(bw / gw, bh / gh)
        cx, cy = x0 + (bw - gw * sc) / 2, y0 + (bh - gh * sc) / 2
        s.shapes.add_picture(f"{B}/movie_{name}.gif", Emu(int(cx * k)), Emu(int(cy * k)), Emu(int(gw * sc * k)), Emu(int(gh * sc * k)))
        print(f, "movie", name, "box", (x0, y0, bw, bh))
prs.save("deck.pptx")
print("deck.pptx:", len(pages), "slides")
