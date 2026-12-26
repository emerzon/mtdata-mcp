// @vitest-environment jsdom
import { screen, waitFor } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'
import { saveJSON } from './lib/storage'
import { WATCHLIST_STORAGE_KEY } from './lib/watchlist'
import { answers } from './test/answers'
import { sentTo, type SentRequest } from './test/page'
import { LIVE, openWorkspace } from './test/workspace'

vi.mock('./components/OHLCChart')

const LINES = ['Idea entry', 'Idea TP', 'Idea SL']

async function openIdea(changes: Parameters<typeof openWorkspace>[0] = {}) {
  const page = await openWorkspace(changes)
  await page.press('Idea')
  return { ...page, compose: () => page.press('Compose idea'), requests: () => sentTo(page.sent, 'trade-ideas') }
}

describe('typing into the Idea panel', () => {
  it.each(['0.25', '0.1', '0.05', '1.5'])('sends a risk of %s as it was typed', async (risk) => {
    const { fill, compose, requests } = await openIdea()
    await fill('Risk %', risk)
    await fill('Horizon', '24')
    await compose()
    await waitFor(() => expect(requests()).toEqual([
      { symbol: 'EURUSD', timeframe: 'H1', direction: 'auto', horizon: 24, risk_pct: Number(risk) },
    ]))
  })

  it('takes the commission that the server asks for, and leaves it out if the field is empty', async () => {
    const { fill, compose, requests } = await openIdea()
    await compose()
    expect(await screen.findByText(/commission_bps_per_side/)).toBeTruthy()
    await fill('Commission (bps per side)', '0.35')
    await compose()
    await waitFor(() => expect(requests()).toHaveLength(2))
    expect(requests()[0]).not.toHaveProperty('commission_bps_per_side')
    expect(requests()[1]).toMatchObject({ commission_bps_per_side: 0.35 })
    expect(await screen.findByText(/^12 bars · risk 0.5% · commission 0.35 bps · computed/)).toBeTruthy()
  })

  it('says what is wrong with an empty risk instead of sending another one', async () => {
    const { user } = await openIdea()
    const field = screen.getByLabelText<HTMLInputElement>('Risk %')
    await user.clear(field)
    expect(field.value).toBe('')
    expect(screen.getByText('Required.')).toBeTruthy()
    expect(screen.getByRole<HTMLButtonElement>('button', { name: 'Compose idea' }).disabled).toBe(true)
  })
})

describe('an idea', () => {
  it('is composed once from the watchlist, and then only with the button', async () => {
    saveJSON(WATCHLIST_STORAGE_KEY, ['EURUSD'])
    const page = await openWorkspace()
    const requests = () => sentTo(page.sent, 'trade-ideas')
    await page.press('Watch')
    await page.press('Compose an idea for EURUSD')
    expect(await screen.findByText('Order ready')).toBeTruthy()
    await page.fill('Horizon', '144')
    await page.choose('Direction', 'long')
    await page.user.keyboard('{Escape}')
    await page.press('Idea')
    expect(requests()).toHaveLength(1)
    expect(screen.getByText('Order ready')).toBeTruthy()
    expect(page.priceLines()).toEqual(LINES)
    await page.press('Compose idea')
    await waitFor(() => expect(requests()).toHaveLength(2))
    expect(requests()[1]).toMatchObject({ horizon: 144, direction: 'long' })
  })

  it('that is refused says so first, and its lines do, too', async () => {
    const { compose, priceLines } = await openIdea({ 'trade-ideas': answers.idea_refused })
    await compose()
    expect(await screen.findByText('Refused')).toBeTruthy()
    expect(screen.getByText(/^Stand down: Costs take 131%/)).toBeTruthy()
    expect(priceLines()).toEqual(LINES.map((title) => title.replace('Idea', 'Idea (refused)')))
  })

  it('without a side shows both, with the odds and all decimals of the prices, whatever the chart has', async () => {
    const history = (request: SentRequest) => ({ ...LIVE(request), price_precision: 0 }) // as without any bars
    const { compose, priceLines } = await openIdea({ 'trade-ideas': answers.idea_auto, history })
    await compose()
    expect(await screen.findByText('Both sides', { selector: 'div' })).toBeTruthy()
    const [long] = answers.idea_auto.plans!
    expect(screen.getByText(long.take_profit!.toFixed(5))).toBeTruthy()
    expect(screen.getAllByText('Target first')).toHaveLength(2)
    expect(priceLines()).toHaveLength(6)
  })
})
