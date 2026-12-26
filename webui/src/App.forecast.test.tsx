// @vitest-environment jsdom
import { focusManager } from '@tanstack/react-query'
import { act, screen, waitFor, within } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { loadJSON, saveJSON } from './lib/storage'
import { answers } from './test/answers'
import { Failure, sentTo, type SentRequest } from './test/page'
import { openWorkspace } from './test/workspace'

vi.mock('./components/OHLCChart')

afterEach(() => focusManager.setFocused(undefined))

const CURVES = ['forecast', 'lower', 'upper']

/** The page with its forecast panel open. */
async function openPanel(changes: Parameters<typeof openWorkspace>[0] = {}) {
  const page = await openWorkspace(changes)
  await page.press('Forecast')
  await screen.findByRole('option', { name: 'holt' })
  const run = () => page.press('Full Forecast')
  return { ...page, run, requests: () => sentTo(page.sent, 'forecast/price') }
}

describe('typing into the forecast form', () => {
  async function openAdvanced() {
    const page = await openPanel()
    await page.choose('Method', 'holt')
    await page.press('Advanced Options')
    return page
  }

  it('sends numbers as they were typed', async () => {
    const { fill, run, requests } = await openAdvanced()
    await fill('alpha', '0.05')
    await fill('CI Alpha', '0.01')
    await fill('Horizon', '24')
    await run()
    await waitFor(() => expect(requests()).toEqual([{
      symbol: 'EURUSD', timeframe: 'H1', method: 'holt', horizon: 24, ci_alpha: 0.01, quantity: 'price', params: { alpha: 0.05 },
    }]))
  })

  it('offers the values that a parameter can have, and explains them', async () => {
    const { choose, run, requests } = await openAdvanced()
    await choose('Method', 'ensemble')
    await choose('mode', 'rmse_weighted')
    expect(screen.getByText(/^average, or rmse_weighted to give methods with smaller recent errors more weight/)).toBeTruthy()
    await run()
    await waitFor(() => expect(requests()).toMatchObject([{ method: 'ensemble', params: { mode: 'rmse_weighted' } }]))
  })

  it('does not run with a parameter that is no number, and says so beside the field', async () => {
    const { fill, run, requests, press } = await openAdvanced()
    await fill('alpha', 'high')
    expect(screen.getByLabelText('alpha').getAttribute('aria-invalid')).toBe('true')
    expect(screen.getByText('Enter a number, such as 0.5.')).toBeTruthy()
    await press('Advanced Options') // what blocks the buttons stays in view
    expect(screen.getByLabelText('alpha')).toBeTruthy()
    await run()
    expect(requests()).toEqual([])
  })
})

describe('a forecast', () => {
  it('stays on the chart and in the panel until the user removes it', async () => {
    const { user, run, press, curves } = await openPanel()
    await run()
    await waitFor(() => expect(curves()).toEqual(CURVES))
    await user.keyboard('{Escape}')
    await press('click a candle')
    expect(screen.getByRole('button', { name: 'Clear anchor' })).toBeTruthy()
    expect(curves()).toEqual(CURVES)
    await press('Forecast')
    await user.click(screen.getByRole('tab', { name: 'Volatility' }))
    await user.click(screen.getByRole('tab', { name: 'Price' }))
    expect(screen.getByText(/^ensemble · 12 bars · computed \w{3} \d\d:\d\d$/)).toBeTruthy()
    expect(screen.getByText(/at the end .* 90% range/)).toBeTruthy()
    await press('Remove from the chart')
    expect(curves()).toEqual([])
  })

  it('is computed anew each time, also with the settings of an earlier one', async () => {
    const { run, press, fill, curves, requests } = await openPanel()
    await run()
    await waitFor(() => expect(curves()).toEqual(CURVES))
    await press('Remove from the chart')
    await run()
    await waitFor(() => expect(requests()).toHaveLength(2))
    for (const horizon of ['24', '12']) {
      await fill('Horizon', horizon)
      await run()
      await screen.findByText(new RegExp(`^ensemble · ${horizon} bars`))
    }
    expect(requests().map((request) => request.horizon)).toEqual([12, 12, 24, 12])
  })

  it('that failed says why, and is not computed again until the user wants it', async () => {
    const { run, requests } = await openPanel({ 'forecast/price': new Failure(400, { success: false, error: 'Too few bars.' }) })
    await run()
    expect((await screen.findByRole('alert')).textContent).toBe('Too few bars.')
    act(() => { focusManager.setFocused(false); focusManager.setFocused(true) })
    await new Promise((resolve) => setTimeout(resolve, 50))
    expect(requests()).toHaveLength(1)
  })

  it('that was removed does not come back while the next one is computed', async () => {
    const waiting: ((forecast: unknown) => void)[] = []
    const { run, press, curves } = await openPanel({ 'forecast/price': () => new Promise((resolve) => waiting.push(resolve)) })
    await run()
    waiting[0](answers.forecast)
    await waitFor(() => expect(curves()).toEqual(CURVES))
    await press('Remove from the chart')
    await run()
    await waitFor(() => expect(waiting).toHaveLength(2))
    expect(curves()).toEqual([])
    waiting[1](answers.forecast)
    await waitFor(() => expect(curves()).toEqual(CURVES))
  })

  it('arrives although the panel was closed meanwhile', async () => {
    let answer = (_forecast: unknown) => {}
    const { user, run, curves } = await openPanel({ 'forecast/price': () => new Promise((resolve) => { answer = resolve }) })
    await run()
    await user.keyboard('{Escape}')
    answer(answers.forecast)
    await waitFor(() => expect(curves()).toEqual(CURVES))
  })

  it('belongs to its symbol, and is there again when the user comes back', async () => {
    saveJSON('recent_symbols', ['EURUSD'])
    const { run, curves, press, user, requests } = await openPanel({ instruments: { items: [{ symbol: 'USDJPY' }] } })
    await run()
    await waitFor(() => expect(curves()).toEqual(CURVES))
    await press('EURUSD')
    await user.type(screen.getByLabelText('Search instruments'), 'usdjpy{Enter}')
    await waitFor(() => expect(screen.getByRole('button', { name: 'USDJPY' })).toBeTruthy())
    expect(curves()).toEqual([])
    await press('USDJPY')
    await press('EURUSD Recent')
    expect(curves()).toEqual(CURVES)
    expect(requests()).toHaveLength(1)
  })

  it('is not replaced by a late answer to an earlier request', async () => {
    const waiting: ((forecast: unknown) => void)[] = []
    const { run, fill, requests } = await openPanel({ 'forecast/price': () => new Promise((resolve) => waiting.push(resolve)) })
    await run()
    await waitFor(() => expect(waiting).toHaveLength(1))
    await fill('Horizon', '24')
    expect(screen.getByRole<HTMLButtonElement>('button', { name: 'Running...' }).disabled).toBe(true)
    waiting[0](answers.forecast)
    await screen.findByText(/^ensemble · 12 bars/)
    await run()
    await waitFor(() => expect(waiting).toHaveLength(2))
    expect(screen.getByText(/^ensemble · 12 bars/)).toBeTruthy() // until the next one arrives
    waiting[1](answers.forecast)
    expect(await screen.findByText(/^ensemble · 24 bars/)).toBeTruthy()
    expect(requests().map((request) => request.horizon)).toEqual([12, 24])
  })

  it('from the past is compared with the finished bars in words', async () => {
    const { press, run, requests } = await openPanel({
      'forecast/price': {
        ...answers.forecast,
        forecast: answers.forecast.forecast!.map((row, index) => ({
          ...row, time: new Date(answers.history.data[108 + index].time * 1000).toISOString(),
        })),
      },
    })
    await press('click a candle')
    await run()
    await waitFor(() => expect(requests()).toHaveLength(1))
    expect(screen.queryByText(/^After \d+ of 12 bars/)).toBeNull() // a forecast from now has no past
    await press('From Anchor')
    await waitFor(() => expect(requests().at(-1)?.as_of).toMatch(/^2026-12-22 /))
    expect((await screen.findAllByText(/^After 12 of 12 bars: forecast 1\.\d{5}, price 1\.\d{5}, (in|out)side the range\./)).length).toBe(2)
  })
})

describe('volatility', () => {
  it('is that of now unless the user asks for the anchor, and says which one it is', async () => {
    const { user, press, sent } = await openPanel()
    const requests = () => sentTo(sent, 'forecast/volatility')
    await press('click a candle')
    await user.click(screen.getByRole('tab', { name: 'Volatility' }))
    await screen.findByRole('option', { name: 'adaptive' })
    await press('From Now')
    expect(await screen.findByText(/^adaptive · as of now/)).toBeTruthy()
    expect(requests()).toEqual([{ symbol: 'EURUSD', timeframe: 'H1', method: 'adaptive', horizon: 12 }])
    await press('From Anchor')
    expect(await screen.findByText(/^adaptive · as of \w+, 2[12] Dec 2026, \d\d:00/)).toBeTruthy()
    expect(requests().at(-1)?.as_of).toMatch(/^2026-12-22 /)
  })
})

describe('a backtest', () => {
  it('and its form are still there after a look at another tab', async () => {
    const { user, press, fill, sent } = await openPanel()
    await user.click(screen.getByRole('tab', { name: 'Backtest' }))
    const chip = (name: string) => within(screen.getByRole('group', { name: 'Methods to compare' })).getByRole('button', { name })
    await user.click(chip('holt'))
    await fill('Test points', '10')
    await press('Advanced Options')
    await fill('Commission (bps per side)', '0.35')
    await press('Run Backtest')
    await screen.findByRole('table')
    await user.click(screen.getByRole('tab', { name: 'Price' }))
    await user.click(screen.getByRole('tab', { name: 'Backtest' }))
    expect(screen.getByRole('table')).toBeTruthy()
    expect(screen.getByText(/^ensemble, theta, ses, holt · 12 bars · commission 0.35 bps · computed/)).toBeTruthy()
    expect(chip('holt').getAttribute('aria-pressed')).toBe('true')
    expect(sentTo(sent, 'backtest')).toMatchObject([
      { methods: ['ensemble', 'theta', 'ses', 'holt'], steps: 10, horizon: 12, commission_bps_per_side: 0.35 },
    ])
  })
})

describe('stored forecast settings', () => {
  const KEY = 'fc:EURUSD:H1'

  it('are only what the user has changed', async () => {
    const { fill } = await openPanel()
    expect(loadJSON(KEY)).toBeUndefined()
    await fill('Horizon', '24')
    expect(loadJSON(KEY)).toEqual({ version: 2, horizon: '24' })
  })

  it('name a method that the server no longer has, and use the default', async () => {
    saveJSON(KEY, { version: 2, method: 'removed' })
    const { run, requests } = await openPanel()
    expect(screen.getByText("The server has no method 'removed' any more, so ensemble takes its place.")).toBeTruthy()
    await run()
    await waitFor(() => expect(requests()).toMatchObject([{ method: 'ensemble' }]))
  })

  it('complete a filter that an earlier version stored without its mode', async () => {
    saveJSON(KEY, { method: 'arima', denoise: { method: 'whittaker', params: {} } })
    const { run, requests } = await openPanel({
      'denoise/methods': { methods: [{ method: 'whittaker', available: true, description: '', params: [], supports_causal: false }] },
    })
    await waitFor(() => expect(screen.getByRole<HTMLButtonElement>('button', { name: 'Full Forecast' }).disabled).toBe(false))
    await run()
    await waitFor((): void => expect((requests()[0] as { denoise: SentRequest['params'] }).denoise.causality).toBe('zero_phase'))
  })
})
