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

The SVG sources come from the npm package `@lobehub/icons-static-svg`
(MIT license, version 1.107.0, installed under `studio/node_modules`),
rasterized to 128 px with a transparent background by `make_logos.mjs`;
`make_logos.py` resizes the owl.

**Trademarks.** LangGraph, Microsoft, CrewAI and OpenAI names and logos are
trademarks of their respective owners. They are used here only to identify
each project in a factual comparison. Polis is not affiliated with, sponsored
by or endorsed by any of them, and the package's MIT license covers the icon
files, not the trademarks they show. The plain-asyncio baseline has no logo.
