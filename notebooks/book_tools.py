"""Book tools for Build Your Own AI.

byo_image() makes one image per run with Stable Diffusion ("sd")
or OpenAI's gpt-image-2 ("openai"), from a prompt and an optional start image.
Rerun it, switching models as you like, to iterate on a figure.

byo_diagram() turns an indented outline into a Mermaid diagram
in the book's colors and renders it with mermaid.ink. With ai=True, an OpenAI
model tidies the outline into a diagram spec first. Rendering sends the
diagram's Mermaid text to the public mermaid.ink service.
"""
import base64
import io
import os
import re

import requests
from PIL import Image

VERSION = "1.1"

SD_MODEL = "gcuomo/stable-diffusion-v1-5"  # Our public mirror of Stable Diffusion 1.5
OPENAI_IMAGE_MODEL = "gpt-image-2"
DIAGRAM_MODEL = "gpt-5-mini"               # Tidies outlines when ai=True
FIGURE_SIZE = (2400, 1200)                 # Default figure: 2:1 at print resolution

_sd_pipes = {}  # Stable Diffusion loads once per session, then is reused


def _key(name):
    """Read an API key from Colab Secrets, or from the environment."""
    try:
        from google.colab import userdata
        key = userdata.get(name)
    except Exception:  # Not in Colab, or the secret isn't set
        key = os.getenv(name)
    if not key:
        raise RuntimeError(f"{name} is missing: add it to Colab Secrets with notebook access on")
    return key


def _open(image):
    """Accept an image from an earlier run, a file path, or a URL."""
    if image is None or isinstance(image, Image.Image):
        return image
    if str(image).startswith("http"):
        response = requests.get(image, timeout=60)
        response.raise_for_status()
        return Image.open(io.BytesIO(response.content))
    return Image.open(image)


def fit(img, w, h):
    """Scale img to fit inside w x h and pad with white (no cropping)."""
    img = img.convert("RGB")
    s = min(w / img.width, h / img.height)
    img = img.resize((round(img.width * s), round(img.height * s)), Image.LANCZOS)
    out = Image.new("RGB", (w, h), "white")
    out.paste(img, ((w - img.width) // 2, (h - img.height) // 2))
    return out


def _stable_diffusion(prompt, start, negative, strength, seed):
    import torch
    from diffusers import (DPMSolverMultistepScheduler, StableDiffusionImg2ImgPipeline,
                           StableDiffusionPipeline)

    if not _sd_pipes:
        cuda = torch.cuda.is_available()
        pipe = StableDiffusionPipeline.from_pretrained(
            SD_MODEL, dtype=torch.float16 if cuda else torch.float32
        ).to("cuda" if cuda else "cpu")
        pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
        _sd_pipes["text"] = pipe
        _sd_pipes["image"] = StableDiffusionImg2ImgPipeline(**pipe.components)

    pipe = _sd_pipes["text"]
    settings = dict(negative_prompt=negative, guidance_scale=7,
                    generator=torch.Generator(pipe.device).manual_seed(seed))
    if start is None:  # Draw from the prompt alone, at SD 1.5's 3:2 sweet spot
        return pipe(prompt, width=768, height=512, num_inference_steps=30,
                    **settings).images[0]
    # Redraw the start image in the prompt's style; lower strength stays closer to it
    return _sd_pipes["image"](prompt, image=fit(start, 768, 512), strength=strength,
                              num_inference_steps=40, **settings).images[0]


def _openai(prompt, start, quality):
    from openai import OpenAI

    client = OpenAI(api_key=_key("OPENAI_API_KEY"))
    settings = dict(model=OPENAI_IMAGE_MODEL, prompt=prompt, size="1536x1024",
                    quality=quality)
    if start is None:
        result = client.images.generate(**settings)
    else:  # Use the start image as a reference
        buffer = io.BytesIO()
        start.convert("RGB").save(buffer, format="PNG")
        result = client.images.edit(image=("start.png", buffer.getvalue(), "image/png"),
                                    **settings)
    return Image.open(io.BytesIO(base64.b64decode(result.data[0].b64_json)))


def _versions(folder, suffix):
    """Return the version numbers already saved in folder, such as 1 for v1_raw.png."""
    os.makedirs(folder, exist_ok=True)
    found = (re.fullmatch(rf"v(\d+){re.escape(suffix)}", f) for f in os.listdir(folder))
    return sorted(int(m.group(1)) for m in found if m)


def byo_image(prompt, model="sd", image=None, figure=None, negative=None,
               strength=0.5, seed=7, quality="medium", size=FIGURE_SIZE):
    """Make one image with Stable Diffusion (model="sd") or gpt-image-2 (model="openai").

    image:    optional start image: a file, a URL, an earlier result, or, with
              figure set, "last" or a version such as "v2"
    figure:   name such as "f01001". Each run saves the next version in that
              folder: vN.png (padded to size), vN_raw.png (input for later
              runs), and a line in recipe.txt so the final recipe is on record
    negative, strength, seed: Stable Diffusion only (OpenAI ignores them)
    quality:  OpenAI only: "low", "medium", or "high" (higher costs more)
    size:     saved figure size in pixels; the default is 2:1, (2400, 1600) is 3:2
    """
    source = image if isinstance(image, str) or image is None else "earlier result"
    if figure and isinstance(image, str) and re.fullmatch(r"last|v\d+", image):
        versions = _versions(figure, "_raw.png")
        n = (versions[-1] if versions else None) if image == "last" else int(image[1:])
        if n not in versions:
            raise ValueError(f"{figure} has no saved version {image} yet")
        image, source = os.path.join(figure, f"v{n}_raw.png"), f"v{n}"
    start = _open(image)

    if model == "sd":
        img = _stable_diffusion(prompt, start, negative, strength, seed)
    elif model == "openai":
        img = _openai(prompt, start, quality)
    else:
        raise ValueError('model must be "sd" or "openai"')

    shown = fit(img, *size)
    if figure:
        n = 1 + max(_versions(figure, "_raw.png") or [0])
        img.save(os.path.join(figure, f"v{n}_raw.png"))
        shown.save(os.path.join(figure, f"v{n}.png"))
        settings = (f"strength={strength} seed={seed} negative={negative!r}"
                    if model == "sd" else f"quality={quality}") + f" size={size[0]}x{size[1]}"
        with open(os.path.join(figure, "recipe.txt"), "a") as log:
            log.write(f"v{n}: model={model} image={source} {settings}\n"
                      f"    prompt={prompt!r}\n")
        print(f"Saved {figure}/v{n}.png ({size[0]}x{size[1]})")
    try:
        from IPython.display import display
        display(shown)
    except ImportError:
        pass
    return img


# ---------------------------------------------------------------------------
# byo_diagram
# ---------------------------------------------------------------------------
# Book theme by depth: (fill, text color, font size). Deeper levels reuse the last.
THEME = [("#ff0000", "#ffffff", "32px"),   # Root
         ("#0000f0", "#ffffff", "28px"),   # Major steps
         ("#ffff00", "#000000", "24px")]   # Supporting steps


def _outline_items(outline):
    """Turn an indented outline into (label, depth) pairs."""
    lines = [(len(l) - len(l.lstrip()), l.strip().lstrip("-*").strip())
             for l in outline.splitlines() if l.strip()]
    indents = sorted({indent for indent, _ in lines})
    items = [(label, indents.index(indent)) for indent, label in lines]
    if sum(depth == 0 for _, depth in items) != 1:
        raise ValueError("The outline needs exactly one top line (the root)")
    return items


def _ai_items(outline, direction):
    """Ask an OpenAI model to tidy the outline into a tree, then flatten it."""
    from typing import List
    from openai import OpenAI
    from pydantic import BaseModel

    class Node(BaseModel):
        label: str
        children: List["Node"]
    Node.model_rebuild()

    client = OpenAI(api_key=_key("OPENAI_API_KEY"))
    parse = getattr(client.chat.completions, "parse", None) or client.beta.chat.completions.parse
    result = parse(model=DIAGRAM_MODEL, response_format=Node, messages=[
        {"role": "system", "content":
            "Turn the outline into one diagram tree for Mermaid. Keep the "
            "user's hierarchy and wording, keep labels short, use <br> for "
            "line breaks in long labels, and don't invent branches."},
        {"role": "user", "content": f"Direction: {direction}\n\n{outline}"}])
    root = result.choices[0].message.parsed

    items = []
    def walk(node, depth):
        items.append((node.label, depth))
        for child in node.children:
            walk(child, depth + 1)
    walk(root, 0)
    return items


def _mermaid_text(items, direction):
    """Write Mermaid: the root fans out to major steps; each step's details chain below it."""
    lines, edges = [f"graph {direction}"], []
    latest = {}      # depth -> id of the latest node at that depth
    last_child = {}  # parent id -> id of its latest child
    labels = {}
    for label, depth in items:
        parent = latest.get(depth - 1)
        if depth == 0:
            node_id = "A"
        elif depth == 1:
            node_id = chr(ord("A") + 1 + sum(1 for _, d in edges if d == 1))
        else:
            node_id = f"{parent}_{sum(1 for (p, _), _ in edges if p == parent) + 1}"
        if parent:   # Major steps hang off the root; details chain one after another
            source = parent if depth == 1 else last_child.get(parent, parent)
            edges.append(((parent, (source, node_id)), depth))
            last_child[parent] = node_id
        latest[depth] = node_id
        labels[node_id] = label.replace('"', "#quot;")
        fill, color, size = THEME[min(depth, len(THEME) - 1)]
        lines.append(f"style {node_id} fill:{fill},stroke:#000000,stroke-width:2px,"
                     f"color:{color},font-size:{size}")
    lines.append("")
    for (_, (source, target)), _ in sorted(edges, key=lambda e: e[1] != 1):  # Root's edges first
        lines.append(f'{source}["{labels[source]}"] --> {target}["{labels[target]}"]')
    return "\n".join(lines)


def _render_mermaid(text):
    """Render Mermaid text with mermaid.ink; return (png bytes, svg bytes)."""
    server = os.getenv("MERMAID_INK_SERVER", "https://mermaid.ink")
    code = base64.urlsafe_b64encode(text.encode("utf-8")).decode("ascii")
    png = requests.get(f"{server}/img/{code}?type=png&width=1200&scale=2", timeout=60)
    if not png.ok:  # Fall back to the default size
        png = requests.get(f"{server}/img/{code}?type=png", timeout=60)
    png.raise_for_status()
    svg = requests.get(f"{server}/svg/{code}", timeout=60)
    return png.content, (svg.content if svg.ok else None)


def byo_diagram(outline=None, mermaid=None, direction="TB", ai=True, figure=None):
    """Make one diagram from an indented outline, or from your own Mermaid text.

    outline:   indented text, one box per line; the top line is the root
    mermaid:   Mermaid text to render as is (skips the outline and the AI)
    direction: "TB" (top to bottom) or "LR" (left to right)
    ai:        True lets an OpenAI model tidy the outline first; False uses it as typed
    figure:    name such as "f03005". Each run saves vN.png, vN.svg, and vN.mmd in
               that folder and logs its settings in recipe.txt

    Prints and returns the Mermaid text, so you can edit it and pass it back as mermaid=.
    """
    mermaid_given = mermaid is not None
    source = "your Mermaid text (see the .mmd file)" if mermaid_given else f"outline, ai={ai}"
    if mermaid is None:
        if not outline:
            raise ValueError("Pass an outline or Mermaid text")
        items = _ai_items(outline, direction) if ai else _outline_items(outline)
        mermaid = _mermaid_text(items, direction)
    print(mermaid)
    png, svg = _render_mermaid(mermaid)

    if figure:
        n = 1 + max(_versions(figure, ".mmd") or [0])
        base = os.path.join(figure, f"v{n}")
        with open(base + ".mmd", "w") as f:
            f.write(mermaid)
        with open(base + ".png", "wb") as f:
            f.write(png)
        if svg:
            with open(base + ".svg", "wb") as f:
                f.write(svg)
        with open(os.path.join(figure, "recipe.txt"), "a") as log:
            log.write(f"v{n}: diagram from {source}, direction={direction}\n"
                      + (f"    outline={outline!r}\n" if not mermaid_given else ""))
        print(f"Saved {base}.png, .svg, and .mmd")
    try:
        from IPython.display import Image as Show, display
        display(Show(png))
    except ImportError:
        pass
    return mermaid
