import catalog from "./catalog.json";
import type { Provider } from "./types";

/** The built-in provider catalog (a copy of polis/studio/catalog.json),
 *  so pages can show providers before a backend is connected. */
export const PROVIDERS = catalog as Provider[];

/** The backend's free scripted model, offered when it runs with --demo. */
export const DEMO_PROVIDER: Provider = {
  id: "demo", name: "Polis demo", logo: "../glaux.png", style: "openai", base_url: "", key_env: "",
  docs_url: "", keys_url: "", local: true, fields: [], models: [],
  tagline: "Free, scripted answers so you can try flows before you add a key.",
};

export function providerById(id: string): Provider | undefined {
  if (id === "demo") return DEMO_PROVIDER;
  return PROVIDERS.find((p) => p.id === id);
}
