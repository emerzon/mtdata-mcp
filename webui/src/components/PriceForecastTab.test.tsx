// @vitest-environment jsdom
import { screen, waitFor } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'
import { renderPage, sentTo, serve } from '../test/page'
import { PriceForecastTab } from './PriceForecastTab'

const methods = [
  {
    method: 'holt', available: true, requires: [], description: '',
    params: [
      { name: 'alpha', type: 'float|null', description: 'Weight of the latest price (0-1, estimated if omitted).' },
      { name: 'damped', type: 'bool' },
      { name: 'lags', type: 'list' },
    ],
  },
]
const forecast = { forecast: [{ time: '2026-12-22T15:00Z', value: 1.07 }] }

async function openTab() {
  localStorage.setItem('fc:EURUSD:H1', JSON.stringify({ method: 'holt', horizon: 12 }))
  const sent = serve({ methods: { methods }, models: { models: [] }, 'forecast/price': forecast })
  const { user } = renderPage(
    <PriceForecastTab symbol="EURUSD" timeframe="H1" onResult={vi.fn()} denoiseOpen={false} onDenoiseOpenChange={vi.fn()} />
  )
  await user.click(await screen.findByRole('button', { name: 'Advanced Options' }))
  await screen.findByLabelText('alpha')
  const run = () => user.click(screen.getByRole('button', { name: 'Full Forecast' }))
  return { sent, user, run }
}

describe('typing into the forecast form', () => {
  it.each(['0.05', '0.01', '0.001', '1.05'])('sends a method parameter of %s as it was typed', async (alpha) => {
    const { sent, user, run } = await openTab()
    await user.type(screen.getByLabelText('alpha'), alpha)
    await run()
    await waitFor(() => expect(sentTo(sent, 'forecast/price')).toMatchObject([{ params: { alpha: Number(alpha) } }]))
  })

  it('keeps a list as it was typed, also while it is edited', async () => {
    const { sent, user, run } = await openTab()
    const field = screen.getByLabelText<HTMLInputElement>('lags')
    await user.type(field, '[[1, 2, 24]') // "[[" types one bracket
    expect(field.value).toBe('[1, 2, 24]')
    await user.type(field, '{Backspace}, 48]')
    await user.selectOptions(screen.getByLabelText('damped'), 'false')
    await run()
    await waitFor(() => expect(sentTo(sent, 'forecast/price')).toMatchObject([
      { params: { lags: [1, 2, 24, 48], damped: false } },
    ]))
  })

  it('does not run with a parameter that is no number, and says so beside the field', async () => {
    const { sent, user, run } = await openTab()
    await user.type(screen.getByLabelText('alpha'), 'high')
    expect(screen.getByLabelText('alpha').getAttribute('aria-invalid')).toBe('true')
    expect(screen.getByText('Enter a number, such as 0.5.')).toBeTruthy()
    await run()
    expect(sentTo(sent, 'forecast/price')).toEqual([])
  })
})
