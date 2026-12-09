# Painter + Critic multi-agent drawing system (Google ADK 2.14.1)

Two ADK `LlmAgent`s collaborate: a **Painter** draws on a 200x200 canvas with tools, a **Critic** looks at the rendered image and either gives feedback or stops the process.

## Model deviation (Gemini instead of Lehmus Gemma 4 31B)

The Lehmus API is only reachable from the University network/VPN. I work on an employer-managed laptop behind Zscaler, which I am not allowed to disable, so the VPN cannot connect. As in Assignment 2, I therefore used a Gemini key from my personal Google account (`gemini-3.5-flash-lite`, multimodal with tool calling) through its OpenAI-compatible endpoint, still via ADK's `LiteLlm` wrapper. The Lehmus path is kept in the code (`--backend lehmus`, key `LEHMUS_API_KEY`) but was never run.

## Run

```bash
python3.13 -m venv .venv && source .venv/bin/activate   # Python >= 3.11
pip install -r requirements.txt
cp .env.example .env        # fill in JUDGE_API_KEY (Gemini key); never commit .env
python -u painter_critic.py                  # default: Gemini backend, up to 30 rounds
python -u painter_critic.py --max-rounds 5   # shorter run
python -u painter_critic.py --backend lehmus # needs University network + LEHMUS_API_KEY
```

Outputs go to `output/`: `round_001.png`, `round_002.png`, `contact_sheet.png` (all rounds side by side), `conversation_log.json` (every message, tool call and tool result). `run.log` is the full console conversation of the submitted run.

## Subject prompt

> A peaceful landscape at sunset: a large orange sun half-set behind distant blue mountains, a calm lake reflecting the sky, a small brown house with a red roof and a window on the left shore, and a green pine tree next to it.

## Design

- **Pattern: generator-critic loop.** `SequentialAgent` > `LoopAgent(max_iterations=30)` > `[Painter, Critic]`. One loop iteration = one round (Painter, then Critic). All orchestration is ADK-native; there is no manual Python loop around the runner.
- **Feedback path:** the Critic has `output_key="feedback"`; the Painter's instruction contains `{feedback?}`, so ADK injects the latest critique into its prompt.
- **Stopping:** the Critic has ADK's built-in `exit_loop` tool and is told to use it once the drawing is complete. A `before_tool_callback` rejects `exit_loop` before round 6 (`MIN_ROUNDS`), because the model otherwise stopped after round 1-2 with hardly any refinement. This is my own addition: the Critic decides when to stop only after that minimum. The loop also ends at 30 rounds.
- **Vision:** a `before_model_callback` (`attach_canvas`) appends the current canvas as a PNG `Part` (inline data) to the request of both agents, so the Painter sees its work and the Critic judges the actual pixels. The model view is the canvas upscaled 4x with a labelled grid every 25 px, so coordinates can be read off the image. The grid is not in the saved files.
- **Tools (6):** `draw_rectangle`, `draw_line`, `draw_circle`, `draw_ellipse`, `draw_polygon`, `fill_background`. They draw filled shapes (never single pixels) via Pillow. Rectangles/polygons cover large areas and buildings, circles/ellipses cover sun and foliage, lines cover details. Bad arguments (e.g. unknown colour) are returned to the model as an error string instead of crashing.
- **Round counter / saving:** the Painter's `before_agent_callback` increments `state["round"]`; its `after_agent_callback` saves `output/round_NNN.png`.
- **Roles:** the Painter only draws and applies every critique point; the Critic only evaluates (fixed format: WORKS WELL / TO CHANGE / NEXT STEPS with coordinates and colours).
- **Network:** `truststore.inject_into_ssl()` is used so TLS-inspecting proxies (Zscaler) work. The API key is read from `.env`/environment only.

## Observations (submitted run: 2 rounds, Critic stopped with `exit_loop`)

- **Went well:** both rounds produced valid 200x200 PNGs. Round 1 blocked in sky, sun, mountains, lake, house and tree; the Critic checked a 7-item list and gave coordinate-level feedback; the Painter applied it in round 2 (cleaner tree/mountain layering, sky gradient, house with roof and window, reflection stripes). The Painter's tool calls are capped at 30 per round by a callback.
- **Went wrong:** the Critic was too lenient and stopped after round 2 ("TO CHANGE: None") although the sun is wrong: its upper half is hidden and a lower half sits in the lake, i.e. it looks sunk into the water instead of half-set behind the mountains. The lake is a flat dark rectangle and the mountains are simple polygons. Little iterative progress is visible because the Critic stopped early.
- **Design changes after an earlier 6-round run** (kept in git history): removed the artificial minimum-round guard, added a stricter Critic checklist, back-to-front painting order, smallest-correction guidance and a real tool-call cap.
- **Engineering issues:** a wrapper hid the tool signatures from ADK until `functools.wraps` was used; a hung HTTP request led to a 90 s timeout plus retries; the Gemini free tier has a daily request quota.
- **Later attempts (not submitted):** a 4-round variant (minimum 4 rounds, extra sun check) produced a worse picture (sun shrank to an outline). A variant with an explicit round-1 drawing recipe gave a correct half-set sun in round 1 but crashed in round 3 when the Gemini free-tier daily quota ran out, so no complete run exists. The submitted code and outputs are the complete 2-round run above.
