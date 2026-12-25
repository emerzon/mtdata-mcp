/**
 * Pure layout helpers for responsive chart workspace chrome.
 * Widths align with WEBUI_GOAL: ~375 mobile, ~768 tablet, ~1440 desktop.
 */

export type LayoutBreakpoint = 'mobile' | 'tablet' | 'desktop'

/** Tailwind-aligned: <768 mobile, <1280 tablet, else desktop. */
export function resolveLayoutBreakpoint(widthPx: number): LayoutBreakpoint {
  if (!Number.isFinite(widthPx) || widthPx < 0) return 'desktop'
  if (widthPx < 768) return 'mobile'
  if (widthPx < 1280) return 'tablet'
  return 'desktop'
}
