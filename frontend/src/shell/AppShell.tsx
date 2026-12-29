// Application shell: collapsible sidebar (desktop), drawer and bottom bar (mobile),
// top bar with the live session state and the theme switcher.

import { useEffect, useRef, type ReactNode } from "react";

import {
  ROUTE_DESCRIPTIONS,
  ROUTE_LABELS,
  ROUTES,
  THEMES,
  routeHash,
  type RecordingState,
  type Route,
  type ThemeChoice,
} from "./shellModel.ts";

const ICONS: Record<Route | "menu" | "collapse" | "sun" | "moon" | "system" | "close", string> = {
  dashboard: "M3 3h8v8H3zM13 3h8v5h-8zM13 10h8v11h-8zM3 13h8v8H3z",
  reader: "M4 4.5C6.5 3.5 9 3.5 12 5c3-1.5 5.5-1.5 8-.5V19c-2.5-1-5-1-8 .5-3-1.5-5.5-1.5-8-.5zM12 5v14.5",
  memorize: "M6 3h12v18l-6-4-6 4z M9 8h6 M9 12h4",
  search: "M18 10a8 8 0 1 1-16 0 8 8 0 0 1 16 0z M16 16l6 6",
  library: "M9 18V5l11-2v13M9 18a3 3 0 1 1-6 0 3 3 0 0 1 6 0zM20 16a3 3 0 1 1-6 0 3 3 0 0 1 6 0z",
  live: "M12 3a3 3 0 0 1 3 3v6a3 3 0 0 1-6 0V6a3 3 0 0 1 3-3zM5 11a7 7 0 0 0 14 0M12 18v3M8.5 21h7",
  tajweed: "M12 3l2.4 5.2 5.6.6-4.2 3.8 1.2 5.6L12 15.4 7 18.2l1.2-5.6L4 8.8l5.6-.6z",
  progress: "M4 20V10M10 20V4M16 20v-7M22 20H2",
  settings:
    "M12 15a3 3 0 1 0 0-6 3 3 0 0 0 0 6zM19.4 15a1.7 1.7 0 0 0 .3 1.8l.1.1a2 2 0 1 1-2.8 2.8l-.1-.1a1.7 1.7 0 0 0-1.8-.3 1.7 1.7 0 0 0-1 1.5V21a2 2 0 1 1-4 0v-.1a1.7 1.7 0 0 0-1.1-1.5 1.7 1.7 0 0 0-1.8.3l-.1.1a2 2 0 1 1-2.8-2.8l.1-.1a1.7 1.7 0 0 0 .3-1.8 1.7 1.7 0 0 0-1.5-1H3a2 2 0 1 1 0-4h.1a1.7 1.7 0 0 0 1.5-1.1 1.7 1.7 0 0 0-.3-1.8l-.1-.1a2 2 0 1 1 2.8-2.8l.1.1a1.7 1.7 0 0 0 1.8.3H9a1.7 1.7 0 0 0 1-1.5V3a2 2 0 1 1 4 0v.1a1.7 1.7 0 0 0 1 1.5 1.7 1.7 0 0 0 1.8-.3l.1-.1a2 2 0 1 1 2.8 2.8l-.1.1a1.7 1.7 0 0 0-.3 1.8V9a1.7 1.7 0 0 0 1.5 1H21a2 2 0 1 1 0 4h-.1a1.7 1.7 0 0 0-1.5 1z",
  menu: "M3 6h18M3 12h18M3 18h18",
  close: "M6 6l12 12M18 6L6 18",
  collapse: "M15 6l-6 6 6 6",
  sun: "M12 17a5 5 0 1 0 0-10 5 5 0 0 0 0 10zM12 1v2M12 21v2M4.2 4.2l1.4 1.4M18.4 18.4l1.4 1.4M1 12h2M21 12h2M4.2 19.8l1.4-1.4M18.4 5.6l1.4-1.4",
  moon: "M21 12.8A9 9 0 1 1 11.2 3a7 7 0 0 0 9.8 9.8z",
  system: "M3 4h18v12H3zM8 20h8M12 16v4",
};

export function Icon({ name, size = 20 }: { name: keyof typeof ICONS; size?: number }) {
  return (
    <svg
      className="icon"
      width={size}
      height={size}
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.8"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
      focusable="false"
    >
      <path d={ICONS[name]} />
    </svg>
  );
}

/** The eight-pointed star mark, drawn once; decorative only. */
export function BrandMark() {
  return (
    <svg className="brand-mark" viewBox="0 0 32 32" aria-hidden="true" focusable="false">
      <rect x="6" y="6" width="20" height="20" rx="3" />
      <rect x="6" y="6" width="20" height="20" rx="3" transform="rotate(45 16 16)" />
      <circle cx="16" cy="16" r="3.2" />
    </svg>
  );
}

const THEME_LABEL: Record<ThemeChoice, string> = { system: "System", light: "Light", dark: "Dark" };
const THEME_ICON: Record<ThemeChoice, "system" | "sun" | "moon"> = { system: "system", light: "sun", dark: "moon" };

export function ThemeSwitcher({ theme, onChange }: { theme: ThemeChoice; onChange: (t: ThemeChoice) => void }) {
  return (
    <div className="theme-switcher" role="radiogroup" aria-label="Colour theme">
      {THEMES.map((t) => (
        <button
          key={t}
          type="button"
          role="radio"
          aria-checked={theme === t}
          className={theme === t ? "is-active" : undefined}
          onClick={() => onChange(t)}
          title={`${THEME_LABEL[t]} theme`}
        >
          <Icon name={THEME_ICON[t]} size={16} />
          <span className="sr-only">{THEME_LABEL[t]}</span>
        </button>
      ))}
    </div>
  );
}

export function SessionPill({ state, onOpen }: { state: RecordingState; onOpen: () => void }) {
  if (state.key === "ready") return null;
  return (
    <button type="button" className={`session-pill session-pill-${state.key}`} onClick={onOpen} title={state.detail}>
      <span className={state.micLive ? "pulse-dot is-live" : "pulse-dot"} aria-hidden="true" />
      {state.label}
    </button>
  );
}

export interface AppShellProps {
  route: Route;
  collapsed: boolean;
  drawerOpen: boolean;
  theme: ThemeChoice;
  recording: RecordingState;
  testMode: boolean;
  /** The session uses the real CTC model (G10, D-055). */
  realAsr?: boolean;
  onToggleCollapsed: () => void;
  onDrawer: (open: boolean) => void;
  onTheme: (t: ThemeChoice) => void;
  onNavigate: (r: Route) => void;
  children: ReactNode;
}

function NavList({ route, onNavigate }: { route: Route; onNavigate: (r: Route) => void }) {
  return (
    <ul className="nav-list">
      {ROUTES.map((r) => (
        <li key={r}>
          <a
            href={routeHash(r)}
            className={route === r ? "nav-link is-active" : "nav-link"}
            aria-current={route === r ? "page" : undefined}
            onClick={() => onNavigate(r)}
            title={ROUTE_LABELS[r]}
          >
            <Icon name={r} />
            <span className="nav-label">{ROUTE_LABELS[r]}</span>
          </a>
        </li>
      ))}
    </ul>
  );
}

export function AppShell(props: AppShellProps) {
  const { route, collapsed, drawerOpen, theme, recording, testMode, realAsr = false, children } = props;
  const drawerRef = useRef<HTMLDivElement | null>(null);
  useEffect(() => {
    if (!drawerOpen) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") props.onDrawer(false);
    };
    window.addEventListener("keydown", onKey);
    drawerRef.current?.querySelector<HTMLElement>(".nav-link")?.focus();
    return () => window.removeEventListener("keydown", onKey);
  }, [drawerOpen, props]);

  return (
    <div className={`shell${collapsed ? " is-collapsed" : ""}`} data-route={route}>
      <a className="skip-link" href="#main-content">
        Skip to content
      </a>
      <aside className="sidebar" aria-label="Main navigation">
        <a className="sidebar-brand" href="#/welcome" aria-label="Welcome page">
          <BrandMark />
          <span className="brand-text">
            <span className="brand-name">Noor-Al-Mushaf</span>
            <span className="brand-sub">Tilawat Saathi</span>
          </span>
        </a>
        <nav>
          <NavList route={route} onNavigate={props.onNavigate} />
        </nav>
        <div className="sidebar-foot">
          {testMode ? <p className="sidebar-note">TEST MODE server: recognition is scripted.</p> : null}
          {realAsr ? (
            <p className="sidebar-note sidebar-note-real">Speech recognition is active. Check uncertain words against the text.</p>
          ) : null}
          <button
            type="button"
            className="collapse-btn"
            onClick={props.onToggleCollapsed}
            aria-expanded={!collapsed}
            aria-label={collapsed ? "Expand sidebar" : "Collapse sidebar"}
          >
            <Icon name="collapse" size={18} />
          </button>
        </div>
      </aside>

      <div className="drawer-backdrop" hidden={!drawerOpen} onClick={() => props.onDrawer(false)} />
      <div
        ref={drawerRef}
        className={drawerOpen ? "drawer is-open" : "drawer"}
        role="dialog"
        aria-modal="true"
        aria-label="Navigation"
        hidden={!drawerOpen}
      >
        <div className="drawer-head">
          <BrandMark />
          <a href="#/welcome" className="brand-name">Noor-Al-Mushaf</a>
          <button type="button" className="icon-btn" onClick={() => props.onDrawer(false)} aria-label="Close navigation">
            <Icon name="close" />
          </button>
        </div>
        <NavList
          route={route}
          onNavigate={(r) => {
            props.onNavigate(r);
            props.onDrawer(false);
          }}
        />
      </div>

      <div className="workspace">
        <header className="topbar">
          <button type="button" className="icon-btn menu-btn" onClick={() => props.onDrawer(true)} aria-label="Open navigation">
            <Icon name="menu" />
          </button>
          <div className="topbar-title">
            <h1>{ROUTE_LABELS[route]}</h1>
            <p>{ROUTE_DESCRIPTIONS[route]}</p>
          </div>
          <div className="topbar-actions">
            <SessionPill state={recording} onOpen={() => props.onNavigate("live")} />
            <ThemeSwitcher theme={theme} onChange={props.onTheme} />
            <a href="#/settings" className="profile-chip" title="Personalize your practice">
              <span className="avatar" aria-hidden="true">G</span>
              <span className="profile-text">Guest</span>
            </a>
          </div>
        </header>
        <main id="main-content" className="page" tabIndex={-1}>
          {children}
        </main>
      </div>

      <nav className="bottom-nav" aria-label="Main navigation (mobile)">
        {(["dashboard", "reader", "live", "tajweed", "settings"] as const).map((r) => (
          <a
            key={r}
            href={routeHash(r)}
            className={route === r ? "is-active" : undefined}
            aria-current={route === r ? "page" : undefined}
            onClick={() => props.onNavigate(r)}
          >
            <Icon name={r} />
            <span>{{dashboard:"Home",reader:"Read",live:"Recite",tajweed:"Tajweed",settings:"Settings"}[r]}</span>
          </a>
        ))}
      </nav>
    </div>
  );
}
