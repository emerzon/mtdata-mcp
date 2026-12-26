import { screen, waitFor, within } from '@testing-library/react'
import App from '../App'
import { saveJSON } from '../lib/storage'
import { answers } from './answers'
import { renderPage, serve, type SentRequest } from './page'

export const LIVE = (request: SentRequest) => (request.params.include_incomplete ? answers.history_live : answers.history)

/** The same on a weekend. */
export const CLOSED = { history: answers.history_closed, tick: answers.tick_closed, radar: answers.radar_closed }

/** What the API answers to the whole page. */
export const API: Parameters<typeof serve>[0] = {
  timeframes: { timeframes: ['M5', 'H1', 'D1'] },
  ready: answers.ready,
  health: { version: '1.0' },
  history: LIVE,
  tick: answers.tick,
  pivots: answers.pivots,
  'support-resistance': answers.support_resistance,
  confluence: answers.confluence,
  'volume-profile': answers.volume_profile,
  exposure: answers.exposure,
  radar: answers.radar,
  'session-strip': answers.session_strip,
  news: { items: [] },
  methods: answers.methods,
  'volatility/methods': answers.volatility_methods,
  'forecast/volatility': answers.volatility,
  models: { models: [] },
  'forecast/price': answers.forecast,
  backtest: answers.backtest,
  'trade-ideas': answers.idea_long,
}

/** The whole page with EURUSD on it. A test file needs vi.mock('./components/OHLCChart') as well. */
export async function openWorkspace(changes: Parameters<typeof serve>[0] = {}) {
  window.innerWidth = 1440
  saveJSON('last_symbol', 'EURUSD')
  const sent = serve({ ...API, ...changes })
  const page = renderPage(<App />)
  const bars = () => Number(screen.getByLabelText('bars').textContent)
  await waitFor(() => { if (bars() < answers.history.data.length) throw new Error('The chart is empty.') })
  // While a menu is open, the rest of the page is hidden from screen readers.
  const shown = (name: string) =>
    within(screen.getByRole('list', { name, hidden: true })).queryAllByRole('listitem', { hidden: true }).map((row) => row.textContent)
  const press = (name: string | RegExp) => page.user.click(screen.getByRole('button', { name }))
  const fill = async (label: string, text: string) => {
    await page.user.clear(screen.getByLabelText(label))
    await page.user.type(screen.getByLabelText(label), text)
  }
  const choose = (label: string, value: string) => page.user.selectOptions(screen.getByLabelText(label), value)
  /** Switch price levels on or off in their menu. */
  const toggleLevel = async (name: string) => {
    await press('Levels')
    await page.user.click(screen.getByRole('switch', { name }))
    await page.user.keyboard('{Escape}')
  }
  return {
    ...page, sent, bars, press, fill, choose, toggleLevel,
    priceLines: () => shown('price lines'),
    curves: () => shown('curves').filter((name) => name !== 'filtered close'),
  }
}
