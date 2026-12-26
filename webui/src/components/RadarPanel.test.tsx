// @vitest-environment jsdom
import { screen, waitFor } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'
import { loadJSON, saveJSON } from '../lib/storage'
import { WATCHLIST_STORAGE_KEY } from '../lib/watchlist'
import { answers } from '../test/answers'
import { Failure, renderPage, sentTo, serve, type SentRequest } from '../test/page'
import type { RadarRow } from '../types'
import { RadarPanel } from './RadarPanel'

const row = (symbol: string, change = 0.3): RadarRow => ({ ...answers.radar.rows![0], symbol, live_price_change_pct: change })
const stored = () => loadJSON(WATCHLIST_STORAGE_KEY)

function openWatchlist(list: string[] | null, radar: unknown = (request: SentRequest) => ({
  rows: String(request.params.symbols ?? 'EURUSD,USDJPY').split(',').map((name) => row(name)),
})) {
  if (list) saveJSON(WATCHLIST_STORAGE_KEY, list)
  const onSelectSymbol = vi.fn()
  const sent = serve({ radar, 'session-strip': answers.session_strip, news: { items: [] } })
  const page = renderPage(
    <RadarPanel open onClose={vi.fn()} symbol="EURUSD" onSelectSymbol={onSelectSymbol} onComposeIdea={vi.fn()} />
  )
  const names = () => screen.queryAllByRole('button', { name: /^Remove / }).map((button) => button.getAttribute('aria-label')!.slice(7))
  return { ...page, sent, names, onSelectSymbol, scans: () => sentTo(sent, 'radar') }
}

describe('watchlist', () => {
  it('shows the change of the day, whatever the timeframe of the chart', async () => {
    const { scans } = openWatchlist(['EURUSD'])
    expect(await screen.findByText('+0.30%')).toBeTruthy()
    expect(screen.getByText('today')).toBeTruthy()
    expect(scans()).toEqual([{ symbols: 'EURUSD', timeframe: 'D1', rank_by: 'watchlist', limit: 20 }])
    expect(await screen.findByText(/USD\s10,000\.00/)).toBeTruthy()
    expect(screen.getByText('EURUSD: probably open')).toBeTruthy()
  })

  it('shows the last day while the market is closed, and says so once', async () => {
    openWatchlist(['EURUSD'], answers.radar_closed)
    expect(await screen.findByText('last day')).toBeTruthy()
    expect(screen.getByText('last close')).toBeTruthy()
    expect(screen.getByText('0.00%').className).toContain('text-slate-300')
    expect(screen.queryByRole('status')).toBeNull()
  })

  it('takes over the names of the broker, and uses them for the chart', async () => {
    const { user, names, onSelectSymbol } = openWatchlist(['EURUSDM', 'BTCUSD'], (request: SentRequest) => ({
      rows: [row('EURUSDm'), row('BTCUSD')],
      symbol_aliases: String(request.params.symbols).includes('EURUSDM') ? { EURUSDM: 'EURUSDm' } : {},
    }))
    await waitFor(() => expect(names()).toEqual(['EURUSDm', 'BTCUSD']))
    expect(stored()).toEqual(['EURUSDm', 'BTCUSD'])
    await user.click(screen.getByText('EURUSDm'))
    expect(onSelectSymbol).toHaveBeenCalledWith('EURUSDm')
  })

  it('changes the order without another scan', async () => {
    const { user, names, scans } = openWatchlist(['EURUSD', 'USDJPY', 'BTCUSD'])
    await screen.findAllByText('+0.30%')
    await user.click(screen.getByRole('button', { name: 'Move BTCUSD up' }))
    await user.click(screen.getByRole('button', { name: 'Move BTCUSD up' }))
    expect(names()).toEqual(['BTCUSD', 'EURUSD', 'USDJPY'])
    expect(screen.getAllByText('+0.30%')).toHaveLength(3)
    expect(scans()).toHaveLength(1)
  })

  it('keeps the rows while a new symbol is read', async () => {
    let answer = (_radar: unknown) => {}
    const { user } = openWatchlist(['EURUSD'], (request: SentRequest) => (
      request.params.symbols === 'EURUSD' ? { rows: [row('EURUSD')] } : new Promise((resolve) => { answer = resolve })
    ))
    await screen.findByText('+0.30%')
    await user.type(screen.getByLabelText('Add symbol'), 'NOSUCH{Enter}')
    expect(screen.getByText('+0.30%')).toBeTruthy()
    answer({ rows: [row('EURUSD')], missing_symbols: ['NOSUCH'], warnings: answers.radar.warnings, partial_failure: true })
    expect(await screen.findByText('The broker does not have this symbol.')).toBeTruthy()
    expect(screen.queryByRole('status')).toBeNull() // the row says it already
  })

  it('says in each row why it is empty, also if no symbol has data', async () => {
    openWatchlist(['NOSUCH', 'USDSEK'], new Failure(400, {
      success: false, error: 'Evaluated 0 symbol(s). Ranking is incomplete.', rows: [], missing_symbols: ['NOSUCH'],
      failed_symbols: [{ reason: 'Bid/ask quote is unavailable.', count: 1, symbols: ['USDSEK'] }],
    }))
    expect(await screen.findByText('Bid/ask quote is unavailable.')).toBeTruthy()
    expect(screen.getByText('The broker does not have this symbol.')).toBeTruthy()
    expect(screen.queryByText(/Ranking is incomplete/)).toBeNull()
  })

  it('keeps the rows and says what is wrong if the server cannot answer', async () => {
    let answer: unknown = { rows: [row('EURUSD')] }
    const { client } = openWatchlist(['EURUSD'], () => answer)
    await screen.findByText('+0.30%')
    answer = new Failure(503, { success: false, error: 'MT5 terminal is not connected.' })
    void client.invalidateQueries({ queryKey: ['radar'] })
    expect(await screen.findByText('MT5 terminal is not connected.')).toBeTruthy()
    expect(screen.getByText('+0.30%')).toBeTruthy()
  })

  it('shows every other warning, also if all symbols have data', async () => {
    const split = { code: 'possible_stock_split', message: 'TSLA may have been split.' }
    openWatchlist(['TSLA'], { rows: [row('TSLA')], warnings: [split] })
    expect((await screen.findByText(split.message)).closest('[role=status]')).toBeTruthy()
  })

  it('proposes symbols once, and stays empty when the user empties it', async () => {
    const { user, names, scans } = openWatchlist(null)
    await waitFor(() => expect(names()).toEqual(['EURUSD', 'USDJPY']))
    await user.click(screen.getByRole('button', { name: 'Remove EURUSD' }))
    await user.click(screen.getByRole('button', { name: 'Remove USDJPY' }))
    expect(screen.getByText('Add a broker symbol to start a list.')).toBeTruthy()
    expect(stored()).toEqual([])
    expect(scans().map((scan) => scan.symbols)).toEqual([undefined, 'EURUSD,USDJPY', 'USDJPY'])
  })
})
