// @vitest-environment jsdom
import { screen, waitFor } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'
import { sentTo, type SentRequest } from './test/page'
import { openWorkspace } from './test/workspace'

vi.mock('./components/OHLCChart')

describe('settings of support and resistance', () => {
  async function openLevels() {
    const page = await openWorkspace()
    await page.user.click(screen.getByRole('button', { name: 'Levels' }))
    await page.user.click(screen.getByRole('switch', { name: 'Support / Resistance' }))
    await waitFor(() => expect(page.priceLines()).not.toEqual([]))
    return { ...page, requests: () => sentTo(page.sent, 'support-resistance') }
  }

  it('leaves the choice to the server, and says which tolerance it took', async () => {
    const { requests } = await openLevels()
    expect(requests()).toEqual([{ symbol: 'EURUSD', timeframe: 'H1' }])
    expect(screen.getByText(/^Touches within 0\.\d+ form one level \(0\.5 x ATR\(14\) of H1\)\.$/)).toBeTruthy()
  })

  it('asks once for a lookback that is typed key by key', async () => {
    const { requests, user } = await openLevels()
    await user.type(screen.getByLabelText('Lookback (bars)'), '1500{Enter}')
    await waitFor(() => expect(requests().slice(1)).toEqual([{ symbol: 'EURUSD', timeframe: 'H1', lookback: 1500 }]))
    await user.clear(screen.getByLabelText('Lookback (bars)'))
    await user.type(screen.getByLabelText('Lookback (bars)'), '50{Enter}')
    expect(screen.getByText('At least 100.')).toBeTruthy()
    await user.click(screen.getByLabelText('Min touches'))
    expect(requests()).toHaveLength(2)
  })
})

describe('menus and panels', () => {
  const isOpen = (name: string) => screen.queryByRole('dialog', { name }) !== null

  it('close with a second click, and with a click on the chart that does nothing else', async () => {
    const { user } = await openWorkspace()
    for (const name of ['Symbol', 'Levels', 'Lines', 'Indicators', 'Auth']) {
      const button = name === 'Symbol' ? screen.getByText('EURUSD').closest('button')! : screen.getByRole('button', { name })
      await user.click(button)
      expect(isOpen(name)).toBe(true)
      // Nothing outside the menu gets this click, neither its button nor the chart.
      expect(document.body.style.pointerEvents).toBe('none')
      await user.pointer({ target: document.documentElement, keys: '[MouseLeft]' })
      expect(isOpen(name)).toBe(false)
    }
  })

  it('take the focus, and close with Escape one after the other', async () => {
    const { user } = await openWorkspace()
    await user.click(screen.getByRole('button', { name: 'Forecast' }))
    const panel = screen.getByRole('dialog', { name: 'Forecast panel' })
    expect(panel.contains(document.activeElement)).toBe(true)
    await user.click(screen.getByRole('button', { name: 'Lines' }))
    await user.keyboard('{Escape}')
    expect([isOpen('Lines'), isOpen('Forecast panel')]).toEqual([false, true])
    await user.keyboard('{Escape}')
    expect(isOpen('Forecast panel')).toBe(false)
    expect(document.activeElement).toBe(screen.getByRole('button', { name: 'Forecast' }))
  })

  it('leave the page beside a panel usable', async () => {
    const { user, sent } = await openWorkspace()
    await user.click(screen.getByRole('button', { name: 'Idea' }))
    await user.selectOptions(screen.getByLabelText('Timeframe'), 'D1')
    expect(isOpen('Trade idea panel')).toBe(true)
    await waitFor(() => expect(sentTo(sent, 'history').at(-1)?.timeframe).toBe('D1'))
  })
})

describe('symbol search', () => {
  async function openSearch(search: (text: unknown) => unknown) {
    const page = await openWorkspace({ instruments: ({ params }: SentRequest) => search(params.search) })
    await page.user.click(screen.getByText('EURUSD').closest('button')!)
    const field = screen.getByLabelText('Search instruments')
    expect(document.activeElement).toBe(field)
    return { ...page, field, searches: () => sentTo(page.sent, 'instruments').map((params) => params.search) }
  }

  it('waits for a pause in typing, and Enter takes the first hit', async () => {
    const { user, field, searches, sent } = await openSearch((text) => ({ items: [{ symbol: `${String(text).toUpperCase()}.x` }] }))
    await user.type(field, 'usdjpy{Enter}')
    await waitFor(() => expect(screen.getByText('USDJPY.x')).toBeTruthy())
    expect(searches()).toEqual(['usdjpy'])
    expect(sentTo(sent, 'history').at(-1)?.symbol).toBe('USDJPY.x')
  })

  it('keeps the hits while the next ones are read', async () => {
    const { user, field } = await openSearch((text) => (text === 'usd' ? { items: [{ symbol: 'USDJPY' }] } : new Promise(() => {})))
    await user.type(field, 'usd')
    await screen.findByText('USDJPY')
    await user.type(field, 'c')
    await new Promise((resolve) => setTimeout(resolve, 300))
    expect(screen.getByText('USDJPY')).toBeTruthy()
  })
})
