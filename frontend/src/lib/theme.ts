import { useCallback, useSyncExternalStore } from "react";

export type Theme = "dark" | "light";

const KEY = "signvision-theme";

function saved(): Theme | null {
  try {
    const v = localStorage.getItem(KEY);
    return v === "light" || v === "dark" ? v : null;
  } catch {
    return null;
  }
}

/** The theme in use: the saved choice, else the system setting. index.html applies it before the first paint. */
export function currentTheme(): Theme {
  const t = document.documentElement.dataset.theme;
  if (t === "light" || t === "dark") return t;
  return saved() ?? (window.matchMedia?.("(prefers-color-scheme: light)").matches ? "light" : "dark");
}

export function applyTheme(theme: Theme) {
  document.documentElement.dataset.theme = theme;
  try {
    localStorage.setItem(KEY, theme);
  } catch {
    /* private window: the choice just isn't remembered */
  }
}

// Every toggle on the page shares one value (the sidebar and the phone top bar both have one).
const listeners = new Set<() => void>();

function subscribe(fn: () => void) {
  listeners.add(fn);
  return () => listeners.delete(fn);
}

// No saved choice: follow the system setting live (e.g. the computer switches to light mode at sunrise).
window.matchMedia?.("(prefers-color-scheme: light)").addEventListener?.("change", (e) => {
  if (saved()) return;
  document.documentElement.dataset.theme = e.matches ? "light" : "dark";
  listeners.forEach((fn) => fn());
});

export function useTheme() {
  const theme = useSyncExternalStore(subscribe, currentTheme);
  const toggle = useCallback(() => {
    applyTheme(currentTheme() === "dark" ? "light" : "dark");
    listeners.forEach((fn) => fn());
  }, []);
  return { theme, toggle };
}
