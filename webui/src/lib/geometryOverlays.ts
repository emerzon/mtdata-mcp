import { LineStyle } from 'lightweight-charts'
import type {
  ConfluenceResponse,
  ExposureRow,
  PivotLevel,
  PriceLineSpec,
  SupportResistanceLevel,
  TradeIdeaPayload,
  TradePlan,
  VolumeProfileResponse,
} from '../types'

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

export function pivotPriceLines(levels: PivotLevel[] | null | undefined): PriceLineSpec[] {
  if (!levels?.length) return []
  return levels
    .map((level) => {
      const name = String(level.level || '')
      const color = name.startsWith('R') ? '#f97316' : name.startsWith('S') ? '#38bdf8' : '#facc15'
      return line(level.value, color, name, { lineStyle: LineStyle.Dashed, lineWidth: 1 })
    })
    .filter((item): item is PriceLineSpec => item !== null)
}

export function supportResistancePriceLines(
  levels: SupportResistanceLevel[] | null | undefined
): PriceLineSpec[] {
  if (!levels?.length) return []
  return levels
    .map((level, idx) => {
      const color = level.type === 'resistance' ? '#f87171' : '#34d399'
      const title = `${level.type === 'resistance' ? 'Res' : 'Sup'} (${level.touches})`
      return line(level.value, color, title || `sr-${idx}`, {
        lineStyle: LineStyle.Dotted,
        lineWidth: 2,
      })
    })
    .filter((item): item is PriceLineSpec => item !== null)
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

export function ideaPriceLines(plans: TradePlan[]): PriceLineSpec[] {
  return plans.flatMap((plan) => {
    const name = plans.length > 1 ? `Idea ${plan.direction}` : 'Idea'
    return [
      line(plan.entry, '#38bdf8', `${name} entry`),
      line(plan.take_profit, '#22c55e', `${name} TP`),
      line(plan.stop_loss, '#ef4444', `${name} SL`),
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
