/** Keyframes for the landing illustrations. Motion only runs when the
 *  visitor has not asked for reduced motion; the static look stays. */
const CSS = `
.lp-dash-x { background-image: linear-gradient(to right, currentColor 55%, transparent 0); background-size: 10px 2px; background-repeat: repeat-x; background-position: 0 50%; }
.lp-dash-y { background-image: linear-gradient(to bottom, currentColor 55%, transparent 0); background-size: 2px 10px; background-repeat: repeat-y; background-position: 50% 0; }
@media (prefers-reduced-motion: no-preference) {
  .lp-dash-x { animation: lp-dash-x 0.9s linear infinite; }
  .lp-dash-y { animation: lp-dash-y 0.9s linear infinite; }
  .lp-blink { animation: lp-blink 2.6s ease-in-out infinite; }
  .lp-float { animation: lp-float 5s ease-in-out infinite; }
  .lp-ring { transform-origin: center; transform-box: fill-box; animation: lp-ring 2.6s ease-out infinite; }
  .lp-march { animation: lp-march 1.2s linear infinite; }
}
@keyframes lp-dash-x { to { background-position: 10px 50%; } }
@keyframes lp-dash-y { to { background-position: 50% 10px; } }
@keyframes lp-blink { 0%, 100% { opacity: 1; } 50% { opacity: 0.35; } }
@keyframes lp-float { 0%, 100% { transform: translateY(0); } 50% { transform: translateY(-4px); } }
@keyframes lp-ring { 0% { transform: scale(0.6); opacity: 0.7; } 100% { transform: scale(1.8); opacity: 0; } }
@keyframes lp-march { to { stroke-dashoffset: -12; } }
`;

export function LandingMotion() {
  return <style href="polis-landing-motion" precedence="default">{CSS}</style>;
}
