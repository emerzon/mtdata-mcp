import axios from 'axios'
import type {
  HistoryBar,
  HistoryResponse,
  Instrument,
  Tick,
  MethodsMeta,
  VolatilityMethodsMeta,
  DenoiseMethodsMeta,
  WaveletsResponse,
  ModelsResponse,
  ReadyResponse,
  ForecastPayload,
  VolatilityPayload,
  PivotResponse,
  SupportResistanceResponse,
  DenoiseSpecUI,
  ForecastPriceBody,
  ForecastVolBody,
  HealthResponse,
  BacktestBody,
  BacktestResult,
  ConfluenceResponse,
  ExposureResponse,
  NewsResponse,
  RadarResponse,
  SessionStripResponse,
  TradeIdeaBody,
  TradeIdeaPayload,
  VolumeProfileResponse,
  TimeframeCatalog,
} from '../types'
import type { PivotMethod } from '../lib/overlayParams'
import type { ToolCatalogEntry } from '../lib/toolCatalog'

const apiOrigin = String(import.meta.env.VITE_API_BASE ?? '').replace(/\/$/, '')

export const api = axios.create({
  baseURL: `${apiOrigin}/api/v1`,
})

type ApiTokenListener = () => void

let activeApiToken = ''
const apiTokenListeners = new Set<ApiTokenListener>()

/** Return whether this tab currently sends an API bearer token. */
export function getApiTokenConfigured(): boolean {
  return Boolean(activeApiToken)
}

/** Subscribe React controls to the in-memory API credential state. */
export function subscribeApiToken(listener: ApiTokenListener): () => void {
  apiTokenListeners.add(listener)
  return () => apiTokenListeners.delete(listener)
}

export function setApiToken(token: string): void {
  const value = token.trim()
  if (value) {
    api.defaults.headers.common.Authorization = `Bearer ${value}`
  } else {
    delete api.defaults.headers.common.Authorization
  }
  if (value === activeApiToken) return
  activeApiToken = value
  apiTokenListeners.forEach((listener) => listener())
}

/**
 * Standardized error extraction from axios errors.
 */
export function getErrorMessage(error: unknown): string {
  if (axios.isAxiosError(error)) {
    const data: unknown = error.response?.data
    const message = extractErrorText(data)
    return message ?? error.message ?? 'The API request failed'
  }
  if (error instanceof Error) {
    return error.message
  }
  return extractErrorText(error) ?? 'An unknown error occurred'
}

function extractErrorText(value: unknown): string | null {
  if (typeof value === 'string') return value.trim() || null
  if (typeof value === 'number' || typeof value === 'boolean') return String(value)
  if (Array.isArray(value)) {
    const messages = value
      .map((item) => extractErrorText(item))
      .filter((item): item is string => Boolean(item))
    return messages.length ? messages.join('; ') : null
  }
  if (!value || typeof value !== 'object') return null

  const record = value as Record<string, unknown>
  for (const key of ['error', 'message', 'detail', 'msg']) {
    const message = extractErrorText(record[key])
    if (message) return message
  }
  try {
    return JSON.stringify(value)
  } catch {
    return null
  }
}

export async function getTimeframes(): Promise<TimeframeCatalog> {
  const { data } = await api.get<TimeframeCatalog>('timeframes')
  return { ...data, timeframes: data.timeframes ?? [] }
}

export async function searchInstruments(search?: string, limit?: number, signal?: AbortSignal): Promise<Instrument[]> {
  const { data } = await api.get<{ items: Instrument[] }>('instruments', {
    params: { search, limit },
    signal,
  })
  return data.items ?? []
}

export type HistoryParams = {
  symbol: string
  timeframe: string
  limit: number
  start?: string
  end?: string
  denoise?: DenoiseSpecUI
  include_incomplete?: boolean
  indicators?: string
  ohlcv?: string
}

export async function getHistory(params: HistoryParams, signal?: AbortSignal): Promise<HistoryResponse> {
  const query: Record<string, unknown> = {
    symbol: params.symbol,
    timeframe: params.timeframe,
    limit: params.limit,
    start: params.start,
    end: params.end,
    include_incomplete: params.include_incomplete,
    // Old bars are better than no chart. The answer says so if newer ones are missing.
    allow_stale: true,
    timestamp_format: 'epoch',
    indicators: params.indicators,
    ohlcv: params.ohlcv,
  }

  const dn = params.denoise
  if (dn?.method) {
    query.denoise_method = dn.method
    const extras: Record<string, unknown> = {}
    if (dn.params) extras.params = dn.params
    if (dn.columns) extras.columns = dn.columns
    if (dn.when) extras.when = dn.when
    // Always forward causality when present so non-causal methods (l1_trend, etc.)
    // can opt into zero_phase; omit only when unset (server chooses causal default).
    if (dn.causality === 'zero_phase' || dn.causality === 'causal') {
      extras.causality = dn.causality
    }
    if (typeof dn.keep_original === 'boolean') extras.keep_original = dn.keep_original
    if (dn.suffix) extras.suffix = dn.suffix
    if (Object.keys(extras).length) {
      query.denoise_params = JSON.stringify(extras)
    }
  }

  const { data } = await api.get<HistoryResponse>('history', { params: query, signal })
  return {
    ...data,
    data: data.data ?? [],
  }
}

export async function getTick(symbol: string, signal?: AbortSignal): Promise<Tick> {
  const { data } = await api.get<Tick>('tick', { params: { symbol }, signal })
  return data
}

export async function getMethods(): Promise<MethodsMeta> {
  const { data } = await api.get<MethodsMeta>('methods')
  if (!Array.isArray(data?.methods)) {
    throw new Error('Methods response omitted the required methods collection')
  }
  return data
}

export async function getVolatilityMethods(): Promise<VolatilityMethodsMeta> {
  const { data } = await api.get<VolatilityMethodsMeta>('volatility/methods')
  if (!Array.isArray(data?.methods)) {
    throw new Error('Volatility methods response omitted the required methods collection')
  }
  return data
}

export async function getDenoiseMethods(): Promise<DenoiseMethodsMeta> {
  const { data } = await api.get<DenoiseMethodsMeta>('denoise/methods')
  if (!Array.isArray(data?.methods)) {
    throw new Error('Denoise methods response omitted the required methods collection')
  }
  return data
}

export async function getWavelets(): Promise<WaveletsResponse> {
  const { data } = await api.get<WaveletsResponse>('denoise/wavelets')
  return data
}

export async function getModels(method?: string, signal?: AbortSignal): Promise<ModelsResponse> {
  const { data } = await api.get<ModelsResponse>('models', {
    params: method ? { method } : undefined,
    signal,
  })
  if (!Array.isArray(data?.models)) {
    throw new Error('Models response omitted the required models collection')
  }
  return {
    ...data,
    models: data.models,
    count: typeof data.count === 'number' ? data.count : data.models.length,
  }
}

export async function forecastPrice(body: ForecastPriceBody, signal?: AbortSignal): Promise<ForecastPayload> {
  const { data } = await api.post<ForecastPayload>('forecast/price', body, { signal })
  return data
}

export async function forecastVolatility(body: ForecastVolBody, signal?: AbortSignal): Promise<VolatilityPayload> {
  const { data } = await api.post<VolatilityPayload>('forecast/volatility', body, { signal })
  return data
}

export async function runBacktest(body: BacktestBody, signal?: AbortSignal): Promise<BacktestResult> {
  const { data } = await api.post<BacktestResult>('backtest', body, { signal })
  return data
}

export type PivotParams = {
  symbol: string
  timeframe: string
  method?: PivotMethod
}

export async function getPivots(params: PivotParams): Promise<PivotResponse> {
  const { data } = await api.get<PivotResponse>('pivots', { params })
  return data
}

export async function getSupportResistance(params: {
  symbol: string
  timeframe?: string
  lookback?: number
  min_touches?: number
  max_levels?: number
  tolerance_pct?: number
}): Promise<SupportResistanceResponse> {
  const { data } = await api.get<SupportResistanceResponse>('support-resistance', { params })
  return data
}

export async function getConfluence(params: {
  symbol: string
  pivot_timeframe?: string
  sr_timeframe?: string
}): Promise<ConfluenceResponse> {
  const { data } = await api.get<ConfluenceResponse>('confluence', { params })
  return data
}

export async function getVolumeProfile(params: {
  symbol: string
  timeframe?: string
}): Promise<VolumeProfileResponse> {
  const { data } = await api.get<VolumeProfileResponse>('volume-profile', { params })
  return data
}

export async function getExposure(symbol: string): Promise<ExposureResponse> {
  const { data } = await api.get<ExposureResponse>('exposure', { params: { symbol } })
  return data
}

export async function getRadar(params: {
  symbols?: string
  timeframe?: string
  rank_by?: string
  limit?: number
}): Promise<RadarResponse> {
  const { data } = await api.get<RadarResponse>('radar', { params })
  return {
    ...data,
    rows: Array.isArray(data?.rows) ? data.rows : [],
  }
}

export async function getSessionStrip(symbol?: string): Promise<SessionStripResponse> {
  const { data } = await api.get<SessionStripResponse>('session-strip', {
    params: symbol ? { symbol } : undefined,
  })
  return data
}

export async function getNews(symbol?: string): Promise<NewsResponse> {
  const { data } = await api.get<NewsResponse>('news', { params: symbol ? { symbol } : undefined })
  return data
}

export async function composeTradeIdea(body: TradeIdeaBody, signal?: AbortSignal): Promise<TradeIdeaPayload> {
  const { data } = await api.post<TradeIdeaPayload>('trade-ideas', body, { signal })
  return data
}

/** Whether MT5 can be used. The 503 of a server without MT5 is an answer, too. */
export async function getReady(signal?: AbortSignal): Promise<ReadyResponse> {
  const { data } = await api.get<ReadyResponse>('ready', {
    signal,
    validateStatus: (status) => (status >= 200 && status < 300) || status === 503,
  })
  // A proxy says 503 as well while the server is down.
  if (typeof data?.ready !== 'boolean') throw new Error('No answer from the API')
  return data
}

export async function getHealth(signal?: AbortSignal): Promise<HealthResponse> {
  const { data } = await api.get<HealthResponse>('health', { signal })
  return data
}

export type ToolsListPagination = {
  total?: number
  returned?: number
  offset?: number
  limit?: number
  has_more?: boolean
  more_available?: number
}

export type ToolsListResponse = {
  success?: boolean
  count?: number
  detail_level?: 'compact' | 'standard' | 'full'
  categories?: Record<string, string[]>
  surfaces?: Record<string, number>
  pagination?: ToolsListPagination
  tools: ToolCatalogEntry[]
}

/** Compact catalog page size used by the Tools runner index fetch. */
export const TOOL_CATALOG_INDEX_LIMIT = 500

export type ToolDetailResponse = {
  success?: boolean
  detail_level?: 'compact' | 'standard' | 'full'
  tool: ToolCatalogEntry
}

export type ToolInvokeResponse = {
  success?: boolean
  tool?: string
  surface?: string
  result?: unknown
}

/**
 * The error of a run that came without an error status. Once the broker has a live order, the server always answers
 * 200, also if something went wrong afterwards, so that no program sends the order again.
 */
export function toolRunError(response: ToolInvokeResponse): string | null {
  return response.success === false ? getErrorMessage(response.result) : null
}

export async function listTools(
  params?: {
    category?: string
    search?: string
    include_fields?: boolean
    detail?: 'compact' | 'standard' | 'full'
    limit?: number
    offset?: number
  },
  signal?: AbortSignal
): Promise<ToolsListResponse> {
  const { data } = await api.get<ToolsListResponse>('tools', {
    params: {
      detail: params?.detail ?? 'compact',
      limit: params?.limit ?? TOOL_CATALOG_INDEX_LIMIT,
      offset: params?.offset,
      category: params?.category || undefined,
      search: params?.search || undefined,
      include_fields: params?.include_fields || undefined,
    },
    signal,
  })
  const tools = Array.isArray(data?.tools) ? data.tools : []
  return {
    ...data,
    tools,
    count: typeof data?.count === 'number' ? data.count : tools.length,
  }
}

function isNamedToolEntry(value: unknown): value is ToolCatalogEntry {
  if (!value || typeof value !== 'object') return false
  const name = (value as { name?: unknown }).name
  return typeof name === 'string' && Boolean(name.trim())
}

export async function getTool(toolName: string, signal?: AbortSignal): Promise<ToolDetailResponse> {
  const { data } = await api.get<ToolDetailResponse>(`tools/${encodeURIComponent(toolName)}`, {
    signal,
  })
  const tool = data?.tool
  if (!isNamedToolEntry(tool)) {
    throw new Error(`Tool detail for '${toolName}' omitted the required tool collection`)
  }
  return {
    ...data,
    tool,
  }
}

export async function invokeTool(
  toolName: string,
  body: { arguments?: Record<string, unknown>; confirm?: boolean },
  /** The server sends a live order with the same key only once. */
  idempotencyKey?: string
): Promise<ToolInvokeResponse> {
  const { data } = await api.post<ToolInvokeResponse>(
    `tools/${encodeURIComponent(toolName)}/invoke`,
    {
      arguments: body.arguments ?? {},
      confirm: Boolean(body.confirm),
    },
    { headers: idempotencyKey ? { 'Idempotency-Key': idempotencyKey } : {} }
  )
  return data
}

export type LiveOutcome = {
  /**
   * `check`: carried out, but not as it should be. `refused`: nothing was carried out.
   * `unclear`: nobody can say whether it was carried out.
   */
  kind: 'done' | 'check' | 'refused' | 'unclear'
  message?: string
  /** What to do now. */
  advice?: string
  /** What else the answer says. */
  details?: Record<string, unknown>
}

type LiveAnswer = { success?: boolean; ambiguous?: boolean; error?: string; message?: string; remediation?: string }

/** Send a request that trades, and tell what became of it. */
export async function invokeLive(
  toolName: string,
  args: Record<string, unknown>,
  idempotencyKey: string
): Promise<LiveOutcome> {
  try {
    const { success, result } = await invokeTool(toolName, { arguments: args, confirm: true }, idempotencyKey)
    if (!result) throw new Error('No answer from the API') // but from a proxy, for example
    const { success: _same, error, message, remediation, ...details } = result as LiveAnswer
    return {
      kind: details.ambiguous ? 'unclear' : success === false ? 'check' : 'done',
      message: error ?? message,
      advice: remediation,
      details,
    }
  } catch (error) {
    // The API gives each refusal a body of its own. Anything else comes from a proxy, or nothing has come back.
    const answer = axios.isAxiosError<LiveAnswer>(error) ? error.response?.data : undefined
    return answer?.success === false
      ? { kind: 'refused', message: getErrorMessage(error), advice: answer.remediation }
      : { kind: 'unclear', message: `The answer got lost: ${getErrorMessage(error)}` }
  }
}
