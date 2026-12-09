"""Painter + Critic multi-agent drawing system built with Google ADK.

Run:  python painter_critic.py [--max-rounds 30] [--backend lehmus|gemini]
"""
import argparse
import asyncio
import io
import json
import os
import functools
import warnings
from pathlib import Path

import truststore

truststore.inject_into_ssl()  # use the OS trust store (needed behind TLS-inspecting proxies)
warnings.filterwarnings("ignore", message=".*LoopAgent.*", category=DeprecationWarning)

from dotenv import load_dotenv
from google.adk.agents import LlmAgent, LoopAgent, SequentialAgent
from google.adk.models.lite_llm import LiteLlm
from google.adk.runners import InMemoryRunner
from google.adk.tools import exit_loop
from google.genai import types
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
load_dotenv(HERE / ".env")

SIZE = 200
SUBJECT = (
    "A peaceful landscape at sunset: a large orange sun half-set behind distant "
    "blue mountains, a calm lake reflecting the sky, a small brown house with a red "
    "roof and a window on the left shore, and a green pine tree next to it."
)
OUT = HERE / "output"

# ---------------------------------------------------------------- canvas ----
canvas = Image.new("RGB", (SIZE, SIZE), "white")
_draw = ImageDraw.Draw(canvas)


def _color(c: str):
    try:
        return c if c.startswith("#") else c.lower()
    except AttributeError:
        return "black"


def _guard(fn):
    @functools.wraps(fn)
    def wrapper(*a, **k):
        try:
            return fn(*a, **k)
        except Exception as e:  # report bad arguments (e.g. unknown colour) back to the model
            return f"error: {e}"
    return wrapper


@_guard
def draw_rectangle(x0: int, y0: int, x1: int, y1: int, color: str, filled: bool = True) -> str:
    """Draw a rectangle with corners (x0,y0) and (x1,y1). Origin (0,0) is top-left; x grows right, y grows down; canvas is 200x200.
    color is a name ('red') or hex ('#ff8800'). filled=True fills it, otherwise only the outline."""
    _draw.rectangle([x0, y0, x1, y1], fill=_color(color) if filled else None, outline=_color(color))
    return "ok"


@_guard
def draw_line(x0: int, y0: int, x1: int, y1: int, color: str, width: int = 1) -> str:
    """Draw a straight line from (x0,y0) to (x1,y1) with the given pixel width. color is a name or hex."""
    _draw.line([x0, y0, x1, y1], fill=_color(color), width=width)
    return "ok"


@_guard
def draw_circle(cx: int, cy: int, radius: int, color: str, filled: bool = True) -> str:
    """Draw a circle centred at (cx,cy). color is a name or hex. filled=False draws only the outline."""
    _draw.ellipse([cx - radius, cy - radius, cx + radius, cy + radius],
                  fill=_color(color) if filled else None, outline=_color(color))
    return "ok"


@_guard
def draw_ellipse(x0: int, y0: int, x1: int, y1: int, color: str, filled: bool = True) -> str:
    """Draw an ellipse inscribed in the bounding box (x0,y0)-(x1,y1). color is a name or hex."""
    _draw.ellipse([x0, y0, x1, y1], fill=_color(color) if filled else None, outline=_color(color))
    return "ok"


@_guard
def draw_polygon(points: list[list[int]], color: str, filled: bool = True) -> str:
    """Draw a polygon through a list of [x, y] points (e.g. [[10,10],[50,10],[30,40]] for a triangle). color is a name or hex."""
    pts = [tuple(p) for p in points]
    _draw.polygon(pts, fill=_color(color) if filled else None, outline=_color(color))
    return "ok"


@_guard
def fill_background(color: str) -> str:
    """Fill the ENTIRE canvas with one colour (erases everything). Use only to start over or set a base colour."""
    _draw.rectangle([0, 0, SIZE, SIZE], fill=_color(color))
    return "ok"


def view_png(with_grid: bool = True) -> bytes:
    """What the models see: the canvas upscaled 4x, with a labelled coordinate grid every 25 px."""
    scale = 4
    img = canvas.resize((SIZE * scale, SIZE * scale), Image.NEAREST)
    if with_grid:
        d = ImageDraw.Draw(img)
        for v in range(0, SIZE + 1, 25):
            d.line([v * scale, 0, v * scale, SIZE * scale], fill=(128, 128, 128), width=1)
            d.line([0, v * scale, SIZE * scale, v * scale], fill=(128, 128, 128), width=1)
            d.text((v * scale + 2, 2), str(v), fill=(0, 0, 0))
            d.text((2, v * scale + 2), str(v), fill=(0, 0, 0))
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


# ------------------------------------------------------------- callbacks ----
def attach_canvas(callback_context, llm_request):
    """before_model_callback: append the current rendered canvas as an image part so the model really sees it."""
    part = types.Part.from_bytes(data=view_png(), mime_type="image/png")
    note = types.Part.from_text(text="Current canvas (200x200, grid lines every 25 px, labelled with pixel coordinates):")
    if llm_request.contents and llm_request.contents[-1].role == "user":
        llm_request.contents[-1].parts += [note, part]
    else:
        llm_request.contents.append(types.Content(role="user", parts=[note, part]))
    return None


def start_round(callback_context):
    callback_context.state["round"] = callback_context.state.get("round", 0) + 1
    callback_context.state["calls"] = 0


MIN_ROUNDS = 3
MAX_TOOL_CALLS = 30


def guard_exit(tool, args, tool_context):
    """before_tool_callback of the Critic: refuse exit_loop before MIN_ROUNDS (returning a dict skips the real tool)."""
    if tool.name == "exit_loop" and tool_context.state.get("round", 0) < MIN_ROUNDS:
        return {"error": f"Too early to stop: at least {MIN_ROUNDS} rounds are required. Give feedback text instead."}
    return None


def limit_tool_calls(tool, args, tool_context):
    """before_tool_callback of the Painter: enforce a per-round tool-call cap (returning a dict skips the real tool)."""
    n = tool_context.state.get("calls", 0) + 1
    tool_context.state["calls"] = n
    if n > MAX_TOOL_CALLS:
        return {"error": f"Tool-call limit of {MAX_TOOL_CALLS} per round reached. Stop drawing and reply with one sentence."}
    return None


def save_round(callback_context):
    """after_agent_callback of the Painter: save this round's image."""
    n = callback_context.state.get("round", 0)
    OUT.mkdir(exist_ok=True)
    canvas.save(OUT / f"round_{n:03d}.png")
    print(f"\n=== Round {n}: saved output/round_{n:03d}.png ===")


# ---------------------------------------------------------------- agents ----
def make_model(backend: str):
    if backend == "gemini":  # Gemini via its OpenAI-compatible endpoint (Lehmus is unreachable from my employer laptop)
        return LiteLlm(model="openai/" + os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite"),
                       api_base=os.environ.get("JUDGE_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai/"),
                       api_key=os.environ["JUDGE_API_KEY"], num_retries=10, timeout=90)
    return LiteLlm(model="openai/jwwqblcgkizlhxjjbkcp", api_base="https://api.lehmus-ai.oulu.fi/v1",
                   api_key=os.environ["LEHMUS_API_KEY"], num_retries=10, timeout=90)


def build(backend: str, max_rounds: int):
    model = make_model(backend)
    painter = LlmAgent(
        name="Painter",
        model=model,
        description="Draws and refines a 200x200 digital painting using drawing tools.",
        instruction=f"""You are the PAINTER in a two-agent team. You draw on a 200x200 pixel canvas (origin top-left, x right, y down) using ONLY your drawing tools.
Subject: {SUBJECT}

You are shown the current canvas image (with a coordinate grid that is NOT part of the drawing). Look at it before drawing.
Critic's latest feedback (empty in the first round): {{feedback?}}

Rules:
- Round 1 recipe (horizon at y=110), in this order: (a) sky bands: rectangles y 0-40 yellow, 40-75 orange, 75-110 red-orange; (b) the COMPLETE sun: circle centre (100,105) radius 25, orange-red; (c) two mountain polygons with base on y=110, e.g. [[0,110],[45,65],[90,110]] and [[110,110],[155,60],[200,110]] in blue, leaving the sun visible between them; (d) lake: rectangle (0,110)-(200,200) in blue, drawn AFTER the sun so the lake hides its lower half; (e) left shore strip, house (rectangle, red triangle roof, yellow window) at x 20-60, pine tree (stacked triangles + trunk) at x 65-85, both clear of the sun; (f) a few orange reflection lines under the sun.
- Later rounds: make ONLY the small edits the critic asks for (max ~8 calls). Never redraw the sun, lake or sky unless asked.
- Later rounds: address EVERY actionable suggestion from the critic's feedback, keep what already works, and add detail. Do not erase the picture.
- Draw back to front; later calls paint over earlier ones: sky (several horizontal bands for a sunset gradient), the COMPLETE sun, then mountains drawn OVER the lower part of the sun so it is half hidden (never redraw the sun after the mountains), lake (top edge = horizon), shoreline, house and tree, small details last (window, door, sun reflection stripes under the sun, tree as stacked triangles with trunk).
- Fix defects with the smallest possible correction: redraw only the affected shape, never paint large rectangles over existing objects. Before each call, consider what it will cover.
- Make roughly 8-20 tool calls per round, then STOP calling tools (the system rejects calls beyond 30 per round); use filled shapes, never single pixels. Do not repeat a call you already made.
- When done, reply with one short sentence describing what you changed.""",
        tools=[draw_rectangle, draw_line, draw_circle, draw_ellipse, draw_polygon, fill_background],
        before_agent_callback=start_round,
        before_tool_callback=limit_tool_calls,
        before_model_callback=attach_canvas,
        after_agent_callback=save_round,
    )
    critic = LlmAgent(
        name="Critic",
        model=model,
        description="Visually reviews the painting and gives feedback or stops the process.",
        instruction=f"""You are the ART CRITIC. You evaluate the Painter's 200x200 digital drawing by LOOKING at the attached image (grid lines and numbers are only coordinate aids).
Intended subject: {SUBJECT}

Check each item separately against the image: (1) sun half hidden by the mountains, (2) no sky-coloured gap or rectangular cutout in the mountains, (3) no tree or other object covers the sun, (4) house body, roof and window all visible, (5) lake with reflection stripes under the sun, (6) sky gradient, (7) latest edit did not damage anything previously correct.
Describe what you SEE honestly; do not claim a defect is fixed unless you can see it is fixed. Suggest corrections that respect back-to-front layer order (e.g. to hide the sun behind mountains, redraw the mountain polygons over it, not the sun over the mountains) and avoid large overpainting.
Respond in exactly this format:
WORKS WELL: (bullets)
TO CHANGE: (bullets, or "None")
NEXT STEPS: (3-6 concrete instructions with approximate pixel coordinates and colours, or "None")

Stopping: call exit_loop ONLY if every checklist item passes, TO CHANGE is "None" and NEXT STEPS is "None"; never call it in a response that lists a required change. The system rejects stopping before round 3. Otherwise do NOT call it. At most {max_rounds} rounds are allowed.""",
        tools=[exit_loop],
        output_key="feedback",
        before_tool_callback=guard_exit,
        before_model_callback=attach_canvas,
    )
    return SequentialAgent(
        name="DrawingSystem",
        sub_agents=[LoopAgent(name="PaintLoop", sub_agents=[painter, critic], max_iterations=max_rounds)],
    )


# ------------------------------------------------------------------ main ----
async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-rounds", type=int, default=30)
    ap.add_argument("--backend", choices=["lehmus", "gemini"], default="lehmus")
    args = ap.parse_args()

    OUT.mkdir(exist_ok=True)
    for f in OUT.glob("round_*.png"):
        f.unlink()
    runner = InMemoryRunner(agent=build(args.backend, args.max_rounds), app_name="painter_critic")
    session = await runner.session_service.create_session(app_name="painter_critic", user_id="user")
    msg = types.Content(role="user", parts=[types.Part.from_text(text=f"Start painting: {SUBJECT}")])
    log = []
    async for ev in runner.run_async(user_id="user", session_id=session.id, new_message=msg):
        if not ev.content or not ev.content.parts:
            continue
        for p in ev.content.parts:
            if p.text:
                entry = {"author": ev.author, "type": "text", "text": p.text}
            elif p.function_call:
                entry = {"author": ev.author, "type": "tool_call", "name": p.function_call.name,
                         "args": dict(p.function_call.args or {})}
            elif p.function_response:
                entry = {"author": ev.author, "type": "tool_result", "name": p.function_response.name,
                         "result": str(p.function_response.response)[:200]}
            else:
                continue
            log.append(entry)
            if entry["type"] == "text":
                print(f"[{ev.author}] {p.text}")
            elif entry["type"] == "tool_call":
                print(f"[{ev.author}] -> {entry['name']}({json.dumps(entry['args'])})")
    (OUT / "conversation_log.json").write_text(json.dumps(log, indent=1))
    n = len(list(OUT.glob("round_*.png")))
    print(f"\nDone: {n} round image(s) in {OUT}")


if __name__ == "__main__":
    asyncio.run(main())
