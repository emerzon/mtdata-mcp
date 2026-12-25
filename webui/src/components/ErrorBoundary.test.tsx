// @vitest-environment jsdom
import { screen } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { loadJSON, saveJSON } from '../lib/storage'
import { renderPage } from '../test/page'
import { ErrorBoundary } from './ErrorBoundary'

// React reports each caught error there.
beforeEach(() => void vi.spyOn(console, 'error').mockImplementation(() => {}))

function Part({ price }: { price?: number }) {
  return <p>{price!.toFixed(2)}</p>
}

const part = (price?: number, retryOn = 'EURUSD') => (
  <ErrorBoundary name="The chart" retryOn={retryOn}><Part price={price} /></ErrorBoundary>
)

describe('a part of the page that cannot be drawn', () => {
  it('says so, and is there again once the cause is gone', async () => {
    const { user, rerender } = renderPage(part())
    expect(screen.getByRole('alert').textContent).toMatch(/^The chart cannot be shown\..*toFixed/)
    rerender(part(1.5))
    expect(screen.queryByText('1.50')).toBeNull()
    await user.click(screen.getByRole('button', { name: 'Try again' }))
    expect(screen.getByText('1.50')).toBeTruthy()
  })

  it('is drawn again for another symbol, and fails there once more if it has to', () => {
    const { rerender } = renderPage(part())
    rerender(part(undefined, 'USDJPY'))
    expect(screen.getByRole('alert')).toBeTruthy()
    rerender(part(1.5, 'EURGBP'))
    expect(screen.getByText('1.50')).toBeTruthy()
  })

  it('can be freed from a stored setting that breaks it', async () => {
    const reload = vi.fn()
    vi.stubGlobal('location', { reload })
    saveJSON('last_symbol', 'EURUSD')
    const { user } = renderPage(part())
    await user.click(screen.getByRole('button', { name: /^Delete all settings/ }))
    expect(loadJSON('last_symbol')).toBeUndefined()
    expect(reload).toHaveBeenCalledOnce()
  })
})
