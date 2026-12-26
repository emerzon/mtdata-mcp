/** Real answers of the API, recorded by tests/core/web_api/test_page_answers.py. */

import type { ToolDetailResponse, ToolInvokeResponse } from '../api/client'
import type {
  BacktestResult,
  ConfluenceResponse,
  ExposureResponse,
  ForecastPayload,
  HistoryResponse,
  MethodsMeta,
  PivotResponse,
  RadarResponse,
  ReadyResponse,
  SessionStripResponse,
  SupportResistanceResponse,
  Tick,
  TradeIdeaPayload,
  VolatilityMethodsMeta,
  VolatilityPayload,
  VolumeProfileResponse,
} from '../types'
import recorded from './answers.json'

/** A type as JSON knows it, with any text in place of fixed words. */
type Plain<T> = T extends string
  ? string
  : T extends readonly (infer Item)[]
    ? Plain<Item>[]
    : T extends object
      ? { [Name in keyof T]: Plain<T[Name]> }
      : T

/** Fails to compile if an answer lacks a field that the page needs, or has another kind of value there. */
const as = <T,>(answer: Plain<T>): T => answer as T

export const answers = {
  history: as<HistoryResponse>(recorded.history),
  history_live: as<HistoryResponse>(recorded.history_live),
  history_indicators: as<HistoryResponse>(recorded.history_indicators),
  history_looking_ahead: as<HistoryResponse>(recorded.history_looking_ahead),
  history_closed: as<HistoryResponse>(recorded.history_closed),
  history_quiet: as<HistoryResponse>(recorded.history_quiet),
  tick: as<Tick>(recorded.tick),
  tick_closed: as<Tick>(recorded.tick_closed),
  tick_quiet: as<Tick>(recorded.tick_quiet),
  pivots: as<PivotResponse>(recorded.pivots),
  support_resistance: as<SupportResistanceResponse>(recorded.support_resistance),
  confluence: as<ConfluenceResponse>(recorded.confluence),
  volume_profile: as<VolumeProfileResponse>(recorded.volume_profile),
  exposure: as<ExposureResponse>(recorded.exposure),
  radar: as<RadarResponse>(recorded.radar),
  radar_closed: as<RadarResponse>(recorded.radar_closed),
  radar_quiet: as<RadarResponse>(recorded.radar_quiet),
  session_strip: as<SessionStripResponse>(recorded.session_strip),
  forecast: as<ForecastPayload>(recorded.forecast),
  volatility: as<VolatilityPayload>(recorded.volatility),
  volatility_methods: as<VolatilityMethodsMeta>(recorded.volatility_methods),
  backtest: as<BacktestResult>(recorded.backtest),
  idea_auto: as<TradeIdeaPayload>(recorded.idea_auto),
  idea_long: as<TradeIdeaPayload>(recorded.idea_long),
  idea_refused: as<TradeIdeaPayload>(recorded.idea_refused),
  methods: as<MethodsMeta>(recorded.methods),
  tool_details: recorded.tool_details as unknown as Record<keyof typeof recorded.tool_details, ToolDetailResponse>,
  order_preview: recorded.order_preview as ToolInvokeResponse,
  order_filled: recorded.order_filled as ToolInvokeResponse,
  order_repeated: recorded.order_repeated as ToolInvokeResponse,
  order_unclear: recorded.order_unclear as ToolInvokeResponse,
  order_refused: recorded.order_refused,
  order_running: recorded.order_running,
  invalid: recorded.invalid,
  ready: as<ReadyResponse>(recorded.ready),
  not_ready: as<ReadyResponse>(recorded.not_ready),
}
