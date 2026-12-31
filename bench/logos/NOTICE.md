# Logos in the benchmark charts

The PNGs in this folder appear next to each system's name in the comparison
charts under `docs/bench/`, so a reader can find a system at a glance.

| file | system | source |
|---|---|---|
| `polis.png` | Polis | Glaux, Polis's own owl (`studio/public/glaux.png`, this repository, MIT) |
| `langgraph.png` | LangGraph | `langgraph-color.svg` |
| `autogen.png` | AutoGen (a Microsoft project) | `microsoft-color.svg` |
| `crewai.png` | CrewAI | `crewai-color.svg` |
| `agents.png` | OpenAI Agents SDK | `openai.svg` |
| `opencode.png` | OpenCode | `opencode.svg` |

The SVG sources come from the npm package `@lobehub/icons-static-svg`
(MIT license, version 1.107.0, installed under `studio/node_modules`),
rasterized to 128 px with a transparent background by `make_logos.mjs`
(`opencode.png` on 2026-12-31, with `make_logos.mjs opencode`, the others earlier);
`make_logos.py` resizes the owl.

**Trademarks.** The LangGraph, Microsoft, CrewAI, OpenAI and OpenCode names and logos
belong to their respective owners (trademarks or brands). They are used here only to identify
each project in a factual comparison. Polis is not affiliated with, sponsored
by or endorsed by any of them, and the package's MIT license covers the icon
files, not the trademarks they show. The plain-asyncio baseline has no logo.
DeepSeek Harness has no logo here because it has no rows in the charts (it was not
benchmarked; see docs/bench/HARNESSES.md).
