import catalog from "./catalog.json";
import type { Provider } from "./types";

/** The built-in provider catalog (a copy of polis/studio/catalog.json),
 *  so pages can show providers before a backend is connected. */
export const PROVIDERS = catalog as Provider[];

export function providerById(id: string): Provider | undefined {
  return PROVIDERS.find((p) => p.id === id);
}
