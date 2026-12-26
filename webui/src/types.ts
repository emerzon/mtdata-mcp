import type { LineStyle } from 'lightweight-charts'

export type TimeframeCatalog = {
  timeframes: string[]
  seconds?: Record<string, number>
}

export type PriceLineSpec = {
  price: number
  color: string
  title: string
  lineStyle?: LineStyle
  lineWidth?: 1 | 2 | 3 | 4
}

export type Instrument = {
  symbol: string
  description?: string
}

export type HistoryBar = {
  time: number // epoch seconds UTC
  open: number
  high: number
  low: number
  close: number
  tick_volume?: number
  volume?: number
  /** Indicator / derived columns from GET /history?indicators= */
  [column: string]: number | string | boolean | undefined
}

export type OutputWarning = {
  code?: string
  message: string
  [key: string]: unknown
}

export type OutputWarningLike = OutputWarning | string

export type HistoryResponse = {
  data: HistoryBar[]
  count: number
  timeframe?: string
  symbol?: string
  success?: boolean
  /** Display-normalized indicator columns present on each row. */
  indicator_columns?: string[]
  indicator_input?: 'pre_ti_denoised_ohlcv' | 'raw_ohlcv'
  indicator_column_suffix?: string
  forming_candle_index?: number
  /** Only if the answer leaves bars out. */
  pagination?: { has_more?: boolean }
  data_as_of?: string
  timestamp_format?: 'iso_utc' | 'iso_offset' | 'epoch_seconds'
  /** Decimals of a price. */
  price_precision?: number
  server_utc_offset_seconds?: number
  server_timezone?: string
  warnings?: OutputWarningLike[]
  denoise_status?: string
  denoise_status_reason?: string
  denoise_applied?: boolean
  denoise_method?: string | string[]
  denoise_columns?: string[]
  denoise_overwrote_columns?: string[]
}

/** Past turning points at about the same price. `range` means that the zone contains the price. */
export type SupportResistanceLevel = {
  type: 'support' | 'resistance' | 'range'
  value: number
  zone_low?: number
  zone_high?: number
  touches: number
  /** `intact`: no close beyond it since the first touch. */
  status?: 'intact' | 'broken' | 'role_reversal'
  /** Side of the level on which price has closed since the last crossing. */
  side?: 'above' | 'below'
}

/** Largest distance between touches that form one level. */
export type LevelTolerance = { price: number; basis: string }

export type PivotLevel = {
  level: string
  value: number
}

export type PivotResponse = {
  levels: PivotLevel[]
  period?: { start?: string; end?: string }
  method: string
  symbol: string
  timeframe: string
}

export type SupportResistanceResponse = {
  symbol: string
  timeframe: string
  /** Nearest first. */
  supports: SupportResistanceLevel[]
  resistances: SupportResistanceLevel[]
  /** Levels whose zone contains the price. */
  ranges: SupportResistanceLevel[]
  tolerance: LevelTolerance
}

/** Compact dedicated-panel forecast row from POST /forecast/price (detail defaults to compact). */
export type CompactForecastRow = {
  time: string
  value?: number
  price?: number
  return?: number
  lower_price?: number
  upper_price?: number
  lower?: number
  upper?: number
}

/** Compact dedicated-panel forecast payload. Tools runner uses generic invoke JSON, not this type. */
export type ForecastPayload = {
  forecast?: CompactForecastRow[]
  quantity?: 'price' | 'return' | 'volatility'
  method?: string
  horizon?: number
  /** Decimals of a price. */
  digits?: number
  /** Close of the last bar that the forecast learned from. */
  last_price?: number
  /** Where a forecast of the present starts. */
  current_price?: number
  forecast_vs_last_price?: {
    direction?: string
    direction_actionable?: boolean
    horizon_delta_pct?: number
  }
  trust_blockers?: string[]
  /** Chance that a price ends outside the range. */
  ci_alpha?: number
  warnings?: OutputWarningLike[]
}

export type VolatilityPayload = {
  symbol: string
  timeframe: string
  method: string
  horizon: number
  /** volatility_horizon in units of the price */
  expected_move?: number
  last_price?: number
  volatility_annualized?: number
  volatility_horizon?: number
}

export type ParamDef = {
  name: string
  type: string
  default?: unknown
  description?: string
  choices?: string[]
  required?: boolean
  minimum?: number
  exclusiveMinimum?: number
  maximum?: number
  exclusiveMaximum?: number
}

export type MethodInfo = {
  method: string
  available: boolean
  requires: string[]
  description: string
  params: ParamDef[]
}

export type MethodsMeta = {
  methods: MethodInfo[]
}

export type VolatilityMethodInfo = {
  method: string
  available: boolean
  requires: string[]
  description?: string
  params: ParamDef[]
  default_proxy?: string
  valid_proxies?: string[]
}

export type VolatilityMethodsMeta = {
  methods: VolatilityMethodInfo[]
}

export type DenoiseMethodInfo = {
  method: string
  available: boolean
  requires?: string
  description: string
  params: ParamDef[]
  supports_causal?: boolean
  requires_causality_opt_in?: boolean
  supports?: { causality?: string[] }
  defaults?: {
    causality?: 'zero_phase' | 'causal'
    when?: 'pre_ti' | 'post_ti'
    keep_original?: boolean
  }
}

export type DenoiseMethodsMeta = {
  methods: DenoiseMethodInfo[]
}

export type WaveletsResponse = {
  available: boolean
  wavelets: string[]
}

export type StoredModelInfo = {
  id?: string
  model_id?: string
  method?: string
  symbol?: string
  timeframe?: string
  path?: string
  [key: string]: unknown
}

export type ModelsResponse = {
  success?: boolean
  count?: number
  models: StoredModelInfo[]
}

export type ReadyResponse = {
  ready: boolean
  components: { mt5_connection: { status: string; error_code?: string } }
}

export type HealthResponse = {
  version: string
  /** The last commit that changed webui/, in the checkout that the server runs from. */
  webui_commit?: string
}

export type DenoiseSpecUI = {
  method?: string
  params?: Record<string, unknown>
  columns?: string | string[]
  when?: 'pre_ti' | 'post_ti'
  causality?: 'zero_phase' | 'causal'
  keep_original?: boolean
  suffix?: string
}

export type ForecastPriceBody = {
  symbol: string
  timeframe?: string
  method?: string
  horizon?: number
  lookback?: number
  as_of?: string
  params?: Record<string, unknown>
  ci_alpha?: number
  quantity?: 'price' | 'return' | 'volatility'
  denoise?: DenoiseSpecUI
}

export type ForecastVolBody = {
  symbol: string
  timeframe?: string
  horizon?: number
  method?: string
  proxy?: string
  params?: Record<string, unknown>
  as_of?: string
  denoise?: DenoiseSpecUI
}

export type BacktestBody = {
  symbol: string
  timeframe?: string
  horizon?: number
  steps?: number
  spacing?: number
  methods?: string[]
  params_per_method?: Record<string, Record<string, unknown>>
  quantity?: 'price' | 'return' | 'volatility'
  commission_bps_per_side?: number
  denoise?: DenoiseSpecUI
  params?: Record<string, unknown>
  detail?: 'compact' | 'full'
}

export type BacktestStatus = 'complete' | 'partial' | 'failed'

export type BacktestVerdict = 'better' | 'worse' | 'no_clear_difference' | 'same_as_benchmark'

export type BacktestResult = {
  success?: boolean
  status?: BacktestStatus
  symbol: string
  timeframe: string
  quantity?: 'price' | 'return' | 'volatility'
  recommendation?: { method: string; beats_benchmark: boolean; explanation: string }
  benchmark?: { method?: string; meaning: string }
  ranked_methods?: BacktestMethodRow[]
  warnings?: OutputWarningLike[]
}

/** One method. Fields without a value for any method are left out of the answer. */
export type BacktestMethodRow = {
  method: string
  status: BacktestStatus
  successful_tests: number
  failed_tests?: number | null
  error_vs_benchmark_pct?: number | null
  verdict?: BacktestVerdict | null
  avg_directional_accuracy?: number | null
  directional_accuracy_low_95?: number | null
  directional_accuracy_high_95?: number | null
  avg_return_per_trade_pct?: number | null
  error?: string | null
}

/** One side of a trade idea. Stop, target and volume are missing if they stand in the order. */
export type TradePlan = {
  direction?: string
  entry?: number
  stop_loss?: number
  take_profit?: number
  volume?: number
  /** What spread, commission and slippage take of the loss at the stop. */
  cost_pct_of_risk?: number
  /** Chance that the price reaches the target before the stop within the horizon, and so on. */
  prob_tp_first?: number
  prob_sl_first?: number
  prob_no_hit?: number
}

export type TradeIdeaBody = {
  symbol: string
  timeframe?: string
  horizon?: number
  direction?: 'auto' | 'long' | 'short'
  take_profit_pct?: number
  stop_loss_pct?: number
  risk_pct?: number
  commission_bps_per_side?: number
}

export type TradeIdeaPayload = TradePlan & {
  success?: boolean
  symbol?: string
  timeframe?: string
  horizon?: number
  /** In words: whether an order is ready, or what speaks against it. */
  decision?: string
  order_ready?: boolean
  blockers?: string[]
  /** The arguments for trade_place, if nothing speaks against the order. */
  order?: {
    symbol: string
    order_type: 'BUY' | 'SELL'
    volume: number
    stop_loss: number
    take_profit: number
  }
  /** One row per side, if no side was given. */
  plans?: TradePlan[]
  warnings?: OutputWarningLike[]
  error?: string
}

export type ConfluenceResponse = {
  success?: boolean
  symbol?: string
  levels?: Array<{
    price: number
    role?: 'below' | 'above' | 'inside'
    range?: { low?: number; high?: number }
  }>
}

export type VolumeProfileResponse = {
  success?: boolean
  symbol?: string
  poc?: number
  vah?: number
  val?: number
  window?: { start: string; end: string }
  /** `m1_bars`: estimated from one-minute bars, not counted from ticks. */
  profile_source?: 'ticks' | 'm1_bars'
  note?: string
  warnings?: OutputWarningLike[]
}

export type ExposureRow = {
  ticket?: number | string
  ticket_exact?: string
  type?: string
  volume?: number
  price?: number
  stop_limit_price?: number
  sl?: number
  tp?: number
}

export type ExposureResponse = {
  success?: boolean
  symbol?: string
  positions?: ExposureRow[]
  pending?: ExposureRow[]
}

export type RadarRow = {
  symbol: string
  bid?: number
  ask?: number
  mid?: number
  last?: number
  bar_close?: number
  spread?: number
  spread_pips?: number
  spread_pct?: number
  quote_usable_for_live_trading?: boolean
  /** Why the quote counts or not. It stands beside the rows if it is the same in all of them. */
  quote_freshness_reason?: string
  /** Change over the last complete bar. */
  price_change_pct?: number
  /** Change from the last complete close to the current bid. */
  live_price_change_pct?: number
}

export type RadarResponse = {
  success?: boolean
  timeframe?: string
  rank_by?: string
  rows?: RadarRow[]
  quote_freshness_reason?: string
  /** The names of the broker for symbols that were asked for in another spelling. */
  symbol_aliases?: Record<string, string>
  missing_symbols?: string[]
  /** Requested symbols without a row, although the broker has them. */
  unavailable_symbols?: string[]
  /** Why symbols have no row. A group names at most ten of them. */
  failed_symbols?: { reason: string; count: number; symbols: string[] }[]
  warnings?: OutputWarningLike[]
  count?: number
  error?: string
}

export type SessionStripResponse = {
  success?: boolean
  account?: {
    server?: string
    equity?: number
    currency?: string
    is_demo?: boolean
  }
  exposure_count?: number
  market_status?: {
    status?: string
    reason?: string
  }
  /** Why a section is missing. */
  failed_sections?: Partial<Record<'account' | 'exposure' | 'market_status', string>>
}

export type NewsRow = {
  bucket: string
  title: string
  source?: string
  kind?: string
  published_at?: string
  scheduled_at?: string
  relative_time?: string
}

export type NewsResponse = {
  success?: boolean
  symbol?: string
  /** In the order of the news tool. The next release can stand below several headlines. */
  items: NewsRow[]
  warnings?: OutputWarningLike[]
}

export type ChartOverlayPane = 'price' | 'rsi' | 'macd' | 'volume'

export type ChartOverlay = {
  name: string
  points: { time: number; value: number; color?: string }[]
  color: string
  lineWidth?: 1 | 2 | 3 | 4
  lineStyle?: 'solid' | 'dashed' | 'dotted'
  /** Stands at the last value on the axis. */
  label?: string
  pane?: ChartOverlayPane
  kind?: 'line' | 'histogram'
  referenceLines?: Array<{ price: number; color: string; title: string }>
}

export type Tick = {
  success: boolean
  symbol: string
  time: string
  timezone?: string
  bid: number
  ask: number
  mid?: number
  last?: number | null
  spread?: number
  spread_pips?: number
  usable_for_live_trading?: boolean
  warnings?: OutputWarningLike[]
}
