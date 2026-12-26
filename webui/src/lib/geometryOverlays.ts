import { LineStyle } from 'lightweight-charts'
import type {
  ConfluenceResponse,
  ExposureRow,
  PivotResponse,
  PriceLineSpec,
  SupportResistanceResponse,
  TradeIdeaPayload,
  TradePlan,
  VolumeProfileResponse,
} from '../types'
import { PIVOT_PERIODS, type PivotPeriod } from './overlayParams'

export type ConfluenceLevel = NonNullable<ConfluenceResponse['levels']>[number]
export type VolumeProfileLevels = Pick<VolumeProfileResponse, 'poc' | 'vah' | 'val' | 'profile_source'>

function line(
  price: number | undefined,
  color: string,
  title: string,
  extras?: Pick<PriceLineSpec, 'lineStyle' | 'lineWidth'>
): PriceLineSpec | null {
  if (typeof price !== 'number' || !Number.isFinite(price) || price <= 0) return null
  return { price, color, title, ...extras }
}

const NEUTRAL = '#94a3b8'

/** "Day R1": the price has often left the pivots of a shorter period long ago, so the title names it. */
export function pivotPriceLines(pivots: PivotResponse | undefined): PriceLineSpec[] {
  if (!pivots) return []
  const period = pivots.timeframe in PIVOT_PERIODS ? PIVOT_PERIODS[pivots.timeframe as PivotPeriod] : pivots.timeframe
  return pivots.levels
    .map(({ level, value }) => {
      const color = level.startsWith('R') ? '#f97316' : level.startsWith('S') ? '#38bdf8' : '#facc15'
      return line(value, color, `${period} ${level}`, { lineStyle: LineStyle.Dashed, lineWidth: 1 })
    })
    .filter((item): item is PriceLineSpec => item !== null)
}

/** Supports, resistances, and both edges of a zone that the price is in. */
export function supportResistancePriceLines(found: SupportResistanceResponse | undefined): PriceLineSpec[] {
  if (!found) return []
  const style = { lineStyle: LineStyle.Dotted, lineWidth: 2 } as const
  return [
    ...found.supports.map((level) => line(level.value, '#34d399', `Sup (${level.touches})`, style)),
    ...found.resistances.map((level) => line(level.value, '#f87171', `Res (${level.touches})`, style)),
    ...found.ranges.flatMap((level) => [level.zone_low, level.zone_high].map(
      (edge) => line(edge, NEUTRAL, `Range (${level.touches})`, style)
    )),
  ].filter((item): item is PriceLineSpec => item !== null)
}

function confluenceKind(level: ConfluenceLevel): string {
  if (level.role === 'below') return 'support'
  if (level.role === 'above') return 'resistance'
  return level.role ?? ''
}

export function confluencePriceLines(levels: ConfluenceLevel[] | null | undefined): PriceLineSpec[] {
  if (!levels?.length) return []
  return levels
    .map((level) => {
      const kind = confluenceKind(level)
      const color = kind === 'support' ? '#34d399' : kind === 'resistance' ? '#fb7185' : '#94a3b8'
      const title = kind ? `Conf ${kind}` : 'Confluence'
      return line(level.price, color, title)
    })
    .filter((item): item is PriceLineSpec => item !== null)
}

export function volumeProfilePriceLines(
  profile: VolumeProfileLevels | null | undefined
): PriceLineSpec[] {
  if (!profile) return []
  const source = profile.profile_source === 'm1_bars' ? ' (from M1 bars)' : ''
  return [
    line(profile.poc, '#a78bfa', `POC${source}`),
    line(profile.vah, '#818cf8', `VAH${source}`),
    line(profile.val, '#818cf8', `VAL${source}`),
  ].filter((item): item is PriceLineSpec => item !== null)
}

/** The sides that an idea plans: the one that was asked for, or both. */
export function ideaPlans(idea: TradeIdeaPayload | null | undefined): TradePlan[] {
  if (!idea) return []
  return idea.plans ?? (idea.entry == null ? [] : [{ ...idea, ...idea.order }])
}

/** Something speaks against the order. Without a side, there is no order to refuse. */
export function isRefused(idea: TradeIdeaPayload): boolean {
  return Boolean(idea.blockers?.length)
}

export function ideaPriceLines(idea: TradeIdeaPayload | undefined): PriceLineSpec[] {
  const plans = ideaPlans(idea)
  const refused = idea !== undefined && isRefused(idea)
  return plans.flatMap((plan) => {
    const name = `${plans.length > 1 ? `Idea ${plan.direction}` : 'Idea'}${refused ? ' (refused)' : ''}`
    return [
      line(plan.entry, refused ? NEUTRAL : '#38bdf8', `${name} entry`),
      line(plan.take_profit, refused ? NEUTRAL : '#22c55e', `${name} TP`),
      line(plan.stop_loss, refused ? NEUTRAL : '#ef4444', `${name} SL`),
    ].filter((item): item is PriceLineSpec => item !== null)
  })
}

export function exposurePriceLines(
  positions: ExposureRow[] | null | undefined,
  pending: ExposureRow[] | null | undefined
): PriceLineSpec[] {
  const lines: PriceLineSpec[] = []
  for (const row of positions ?? []) {
    const ticket = row.ticket_exact ?? (row.ticket != null ? String(row.ticket) : 'pos')
    const open = line(row.price, '#f59e0b', `Pos ${ticket}`)
    if (open) lines.push(open)
    const sl = line(row.sl, '#ef4444', `Pos SL ${ticket}`)
    if (sl) lines.push(sl)
    const tp = line(row.tp, '#22c55e', `Pos TP ${ticket}`)
    if (tp) lines.push(tp)
  }
  for (const row of pending ?? []) {
    const ticket = row.ticket_exact ?? (row.ticket != null ? String(row.ticket) : 'pend')
    const pendingLine = line(row.price, '#94a3b8', `Pend ${ticket}`)
    if (pendingLine) lines.push(pendingLine)
    // A stop-limit order places a limit order at a second price once its trigger is reached.
    const limitLine = line(row.stop_limit_price, '#94a3b8', `Pend limit ${ticket}`)
    if (limitLine) lines.push(limitLine)
  }
  return lines
}
