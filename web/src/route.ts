import { useSyncExternalStore } from "react";

// Addresses are kept after the "#", which a browser never sends to a server: a student's
// number in the address stays on this computer.

function read(): string {
  return window.location.hash.replace(/^#\/?/, "");
}
function listen(changed: () => void): () => void {
  window.addEventListener("hashchange", changed);
  return () => window.removeEventListener("hashchange", changed);
}

/** The parts of the address: `#/students/S00700` is `["students", "S00700"]`. */
export function useRoute(): string[] {
  return useSyncExternalStore(listen, read).split("/").filter(Boolean).map(decode);
}
function decode(part: string): string {
  try {
    return decodeURIComponent(part);
  } catch {
    return part;
  }
}

export function to(...parts: string[]): string {
  return `#/${parts.map(encodeURIComponent).join("/")}`;
}

export function go(...parts: string[]): void {
  window.location.hash = to(...parts);
}
