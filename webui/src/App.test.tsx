// @vitest-environment jsdom
import { screen, waitFor } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'
import { sentTo } from './test/page'
import { openWorkspace } from './test/workspace'

vi.mock('./components/OHLCChart')

describe('settings of support and resistance', () => {
  async function openLevels() {
    const page = await openWorkspace()
    await page.user.click(screen.getByRole('button', { name: 'Levels' }))
    await page.user.click(screen.getAllByRole('button', { name: 'Off' })[1])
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
