// @vitest-environment jsdom
import { screen, waitFor } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'
import type { DenoiseMethodInfo, DenoiseSpecUI } from '../types'
import { renderPage, serve } from '../test/page'
import { DenoiseModal } from './DenoiseModal'

const filter = (method: string, more: Partial<DenoiseMethodInfo> = {}): DenoiseMethodInfo => ({
  method, available: true, description: '', params: [], ...more,
})

async function openDialog(value: DenoiseSpecUI, methods?: DenoiseMethodInfo[]) {
  serve({
    'denoise/methods': methods ? { methods: [...methods, filter('median')] } : () => new Promise(() => {}),
    'denoise/wavelets': { available: true, wavelets: ['db4', 'sym5'] },
  })
  const onApply = vi.fn()
  const { user } = renderPage(<DenoiseModal open title="Chart filter" value={value} onClose={vi.fn()} onApply={onApply} />)
  if (methods) await screen.findByRole('option', { name: 'median' })
  const isEnabled = (name: string) => !screen.getByRole<HTMLButtonElement>('button', { name }).disabled
  return { user, onApply, isEnabled, options: (label: string) => [...screen.getByLabelText<HTMLSelectElement>(label).options].map((o) => o.value) }
}

describe('filter dialog', () => {
  it('waits for the capabilities of a method that was saved without a mode, and can be switched off meanwhile', async () => {
    const { user, onApply, isEnabled } = await openDialog({ method: 'wavelet' })
    expect(isEnabled('Apply')).toBe(false)
    await user.click(screen.getByRole('button', { name: 'Disable' }))
    expect(onApply).toHaveBeenCalledWith(undefined)
  })

  it('needs no capabilities for a saved mode', async () => {
    const { isEnabled } = await openDialog({ method: 'wavelet', causality: 'zero_phase' })
    expect(isEnabled('Apply')).toBe(true)
  })

  it('takes the default mode from the server', async () => {
    const { user, onApply } = await openDialog({ method: 'new_filter' }, [filter('new_filter', { supports_causal: false })])
    await user.click(screen.getByRole('button', { name: 'Apply' }))
    expect(onApply).toHaveBeenCalledWith(expect.objectContaining({ method: 'new_filter', causality: 'zero_phase' }))
  })

  it('asks for another mode if the saved one is unavailable', async () => {
    const { isEnabled, options } = await openDialog(
      { method: 'wavelet', causality: 'causal' }, [filter('wavelet', { supports: { causality: ['zero_phase'] } })]
    )
    expect(options('Causality')).toEqual(['', 'zero_phase'])
    expect(screen.getByText(/The saved mode is unavailable/)).toBeTruthy()
    expect(isEnabled('Apply')).toBe(false)
  })

  it('does not apply a method that the server no longer has', async () => {
    const { isEnabled } = await openDialog({ method: 'removed_filter', causality: 'zero_phase' }, [filter('ema')])
    expect(screen.getByText(/This method is unavailable/)).toBeTruthy()
    expect(isEnabled('Apply')).toBe(false)
  })

  it('offers the wavelets of the server', async () => {
    const params = [
      { name: 'wavelet', type: 'string', default: 'db4' },
      { name: 'mode', type: 'string', default: 'soft', choices: ['soft', 'garrote'] },
    ]
    const { options } = await openDialog({ method: 'wavelet_packet' }, [filter('wavelet_packet', { supports_causal: false, params })])
    await waitFor(() => expect(options('wavelet')).toEqual(['', 'db4', 'sym5']))
    expect(options('mode')).toEqual(['', 'soft', 'garrote'])
  })

  it('needs a valid period, typed key by key', async () => {
    const stl = filter('stl', { supports_causal: false, params: [{ name: 'period', type: 'integer', required: true, minimum: 2 }] })
    const { user, onApply, isEnabled } = await openDialog({ method: 'stl' }, [stl])
    expect(screen.getByText('Required.')).toBeTruthy()
    expect(isEnabled('Apply')).toBe(false)
    await user.type(screen.getByLabelText('period *'), '12')
    await user.click(screen.getByRole('button', { name: 'Apply' }))
    expect(onApply).toHaveBeenCalledWith(expect.objectContaining({ params: { period: 12 } }))
  })
})
