# Painter + Critic multi-agent drawing system (Google ADK 2.14.1)

Two ADK `LlmAgent`s collaborate: a **Painter** draws on a 200x200 canvas with tools, a **Critic** looks at the rendered image and either gives feedback or stops the process.

## Model deviation (Gemini instead of Lehmus Gemma 4 31B)

The Lehmus API is only reachable from the University network/VPN. I work on an employer-managed laptop behind Zscaler, which I am not allowed to disable, so the VPN cannot connect. As in Assignment 2, I therefore used a Gemini key from my personal Google account (`gemini-3.5-flash-lite`, multimodal with tool calling) through its OpenAI-compatible endpoint, still via ADK's `LiteLlm` wrapper. The Lehmus path is kept in the code (`--backend lehmus`, key `LEHMUS_API_KEY`) but was never run.

## Run

```bash
python3.13 -m venv .venv && source .venv/bin/activate   # Python >= 3.11
pip install -r requirements.txt
cp .env.example .env        # fill in JUDGE_API_KEY (Gemini key); never commit .env
python -u painter_critic.py                  # default: Lehmus (Gemma 4 31B), up to 30 rounds; needs University network/VPN + LEHMUS_API_KEY
python -u painter_critic.py --backend gemini # Gemini backend used for the submitted run (needs JUDGE_API_KEY)
python -u painter_critic.py --backend gemini --max-rounds 6   # the exact command used for the submitted run
```

Outputs go to `output/`: `round_001.png` to `round_005.png`, `contact_sheet.png` (all rounds side by side), `conversation_log.json` (every message, tool call and tool result). `run.log` is the full console conversation of the submitted run.

## Subject prompt

> A peaceful landscape at sunset: a large orange sun half-set behind distant blue mountains, a calm lake reflecting the sky, a small brown house with a red roof and a window on the left shore, and a green pine tree next to it.

## Design

- **Pattern: generator-critic loop.** `SequentialAgent` > `LoopAgent(max_iterations=30)` > `[Painter, Critic]`. One loop iteration = one round (Painter, then Critic). All orchestration is ADK-native; there is no manual Python loop around the runner.
- **Feedback path:** the Critic has `output_key="feedback"`; the Painter's instruction contains `{feedback?}`, so ADK injects the latest critique into its prompt.
- **Stopping:** the Critic has ADK's built-in `exit_loop` tool and is told to use it once the drawing is complete. A `before_tool_callback` rejects `exit_loop` before round 3 (`MIN_ROUNDS`), because the model otherwise stopped after round 1-2 with hardly any refinement. This is my own addition: the Critic decides when to stop only after that minimum. The loop also ends at 30 rounds.
- **Vision:** a `before_model_callback` (`attach_canvas`) appends the current canvas as a PNG `Part` (inline data) to the request of both agents, so the Painter sees its work and the Critic judges the actual pixels. The model view is the canvas upscaled 4x with a labelled grid every 25 px, so coordinates can be read off the image. The grid is not in the saved files.
- **Tools (6):** `draw_rectangle`, `draw_line`, `draw_circle`, `draw_ellipse`, `draw_polygon`, `fill_background`. They draw filled shapes (never single pixels) via Pillow. Rectangles/polygons cover large areas and buildings, circles/ellipses cover sun and foliage, lines cover details. Bad arguments (e.g. unknown colour) are returned to the model as an error string instead of crashing.
- **Round counter / saving:** the Painter's `before_agent_callback` increments `state["round"]`; its `after_agent_callback` saves `output/round_NNN.png`.
- **Roles:** the Painter only draws and applies every critique point; the Critic only evaluates (fixed format: WORKS WELL / TO CHANGE / NEXT STEPS with coordinates and colours).
- **Network:** `truststore.inject_into_ssl()` is used so TLS-inspecting proxies (Zscaler) work. The API key is read from `.env`/environment only.

## Observations (submitted run: 5 rounds, Critic stopped with `exit_loop`)

- **Went well:** all 5 rounds produced valid 200x200 PNGs. Round 1 followed an explicit drawing recipe in the Painter prompt (sky bands, complete sun, mountains over it, lake drawn after the sun) and already gave a correct half-set sun behind the mountains with a sky gradient, lake and reflection lines. The Critic checked a 7-item list with coordinate-level feedback, the Painter applied small edits, and the Critic stopped on its own after at least 3 rounds. Tool calls are capped at 30 per round by a callback.
- **Went wrong:** the picture changes little after round 2, because the recipe puts most of the quality into round 1. The house ended up small and on the horizon, the trees are plain triangles and the lake is a flat rectangle. The Critic is still somewhat lenient. Gemini Flash-Lite is a weak model for precise coordinate feedback.
- **Design notes:** `MIN_ROUNDS = 3` rejects `exit_loop` earlier than round 3; this is my own addition (without it the Critic stopped after round 1-2). The explicit round-1 recipe was added after earlier runs showed the sun overlapping mountains in the wrong order. Earlier variants are in git history.
- **Engineering issues:** a wrapper hid the tool signatures from ADK until `functools.wraps` was used; a hung HTTP request led to a 90 s timeout plus retries; the Gemini free tier has a daily request quota that interrupted several runs.
