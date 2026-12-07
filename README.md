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

Outputs go to `output/`: `round_001.png` ... `round_006.png`, `contact_sheet.png` (all rounds side by side), `conversation_log.json` (every message, tool call and tool result). `run.log` is the full console conversation of the submitted run.

## Subject prompt

> A peaceful landscape at sunset: a large orange sun half-set behind distant blue mountains, a calm lake reflecting the sky, a small brown house with a red roof and a window on the left shore, and a green pine tree next to it.

## Design

- **Pattern: generator–critic loop.** `SequentialAgent` > `LoopAgent(max_iterations=30)` > `[Painter, Critic]`. One loop iteration = one round (Painter, then Critic). All orchestration is ADK-native; there is no manual Python loop around the runner.
- **Feedback path:** the Critic has `output_key="feedback"`; the Painter's instruction contains `{feedback?}`, so ADK injects the latest critique into its prompt.
- **Stopping:** the Critic has ADK's built-in `exit_loop` tool and is told to use it once the drawing is complete. A `before_tool_callback` rejects `exit_loop` before round 6 (`MIN_ROUNDS`), because the model otherwise stopped after round 1-2 with hardly any refinement. This is my own addition: the Critic decides when to stop only after that minimum. The loop also ends at 30 rounds.
- **Vision:** a `before_model_callback` (`attach_canvas`) appends the current canvas as a PNG `Part` (inline data) to the request of both agents, so the Painter sees its work and the Critic judges the actual pixels. The model view is the canvas upscaled 4x with a labelled grid every 25 px, so coordinates can be read off the image. The grid is not in the saved files.
- **Tools (6):** `draw_rectangle`, `draw_line`, `draw_circle`, `draw_ellipse`, `draw_polygon`, `fill_background`. They draw filled shapes (never single pixels) via Pillow. Rectangles/polygons cover large areas and buildings, circles/ellipses cover sun and foliage, lines cover details. Bad arguments (e.g. unknown colour) are returned to the model as an error string instead of crashing.
- **Round counter / saving:** the Painter's `before_agent_callback` increments `state["round"]`; its `after_agent_callback` saves `output/round_NNN.png`.
- **Roles:** the Painter only draws and applies every critique point; the Critic only evaluates (fixed format: WORKS WELL / TO CHANGE / NEXT STEPS with coordinates and colours).
- **Network:** `truststore.inject_into_ssl()` is used so TLS-inspecting proxies (Zscaler) work. The API key is read from `.env`/environment only.

## Observations (submitted run: 6 rounds, Critic stopped with `exit_loop`)

- **Went well:** round 1 already blocked in sky, mountains, sun, lake, house and trees; every round produced a valid PNG; the Critic's feedback was concrete (coordinates, colours) and the Painter acted on it. Visible fixes: an awkward rectangular gap in the mountains above the sun (rounds 1-2) was gradually closed with overlapping mountain polygons, the sun was moved behind the mountains, and the house got a proper roof and window.
- **Went wrong:** the art stays flat and geometric (triangle trees, no gradients); the sun is a full disc in front of the mountains rather than half-set behind them; the lake is a plain rectangle with a few orange lines; the Painter sometimes repaints over parts it should keep (e.g. the tree overlapping the sun). The Critic is rather generous and praises most elements; it kept listing small issues but declared the picture finished at round 6.
- **Engineering issues:** a wrapper around the tool functions initially hid their signature from ADK (all calls failed until `functools.wraps` was used); without the guard the Critic stopped after round 1; the early-stop minimum is 6 rounds. One run hung on a stalled HTTP request, so requests now have a 90 s timeout and retries.
- **Attempted refinement (not submitted):** I tried a stricter Critic checklist and a back-to-front draw order for the Painter. Partial runs (5 rounds) showed a sky gradient and a half-set sun, but the lake overpainted the trees and the runs then crashed because the Gemini free-tier daily quota (500 requests/day) was used up. Since that code could not be run to completion, the submitted images, logs and code are from the complete 6-round run described above.
