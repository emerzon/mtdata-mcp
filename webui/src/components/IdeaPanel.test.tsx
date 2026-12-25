// @vitest-environment jsdom
import { screen, waitFor } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'
import { renderPage, sentTo, serve } from '../test/page'
import { IdeaPanel } from './IdeaPanel'

const panel = <IdeaPanel open onClose={vi.fn()} symbol="EURUSD" timeframe="H1" onIdea={vi.fn()} />

describe('typing into the Idea panel', () => {
  it.each(['0.25', '0.1', '0.05', '1.5'])('sends a risk of %s as it was typed', async (risk) => {
    const sent = serve({ 'trade-ideas': { success: true } })
    const { user } = renderPage(panel)
    await user.clear(screen.getByLabelText('Risk %'))
    await user.type(screen.getByLabelText('Risk %'), risk)
    await user.clear(screen.getByLabelText('Horizon'))
    await user.type(screen.getByLabelText('Horizon'), '24')
    await user.click(screen.getByRole('button', { name: 'Compose idea' }))
    await waitFor(() => expect(sentTo(sent, 'trade-ideas')).toEqual([
      { symbol: 'EURUSD', timeframe: 'H1', direction: 'auto', horizon: 24, risk_pct: Number(risk) },
    ]))
  })

  it('says what is wrong with an empty risk instead of sending another one', async () => {
    const { user } = renderPage(panel)
    const field = screen.getByLabelText<HTMLInputElement>('Risk %')
    await user.clear(field)
    expect(field.value).toBe('')
    expect(screen.getByText('Required.')).toBeTruthy()
    expect(screen.getByRole<HTMLButtonElement>('button', { name: 'Compose idea' }).disabled).toBe(true)
  })
})
