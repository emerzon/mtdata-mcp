import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { createElement, type ReactNode } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { denoiseMethodsQuery } from '../api/queries'
import type { DenoiseMethodInfo, DenoiseSpecUI } from '../types'
import { DenoiseModal } from './DenoiseModal'

vi.mock('react-dom', () => ({ createPortal: (children: ReactNode) => children }))

function renderModal(value: DenoiseSpecUI, methods?: DenoiseMethodInfo[]): string {
  vi.stubGlobal('document', { getElementById: () => null, body: {} })
  const client = new QueryClient()
  client.setQueryData(['wavelets'], { available: true, wavelets: ['db4', 'sym5'] })
  if (methods) client.setQueryData(denoiseMethodsQuery.queryKey, { methods })
  try {
    return renderToStaticMarkup(createElement(QueryClientProvider, { client },
      createElement(DenoiseModal, { open: true, value, onClose: vi.fn(), onApply: vi.fn() })
    ))
  } finally {
    client.clear()
  }
}

describe('DenoiseModal metadata readiness', () => {
  afterEach(() => vi.unstubAllGlobals())

  it('disables Apply for a legacy spec until method capabilities resolve, keeping Disable available', () => {
    const markup = renderModal({ method: 'wavelet' })
    expect(markup).toMatch(/<button[^>]*disabled=""[^>]*>Apply<\/button>/)
    expect(markup).toMatch(/<button(?:(?!disabled)[^>])*>Disable<\/button>/)
  })

  it('allows an explicit saved causality without waiting for metadata', () => {
    const markup = renderModal({ method: 'wavelet', causality: 'zero_phase' })
    expect(markup).toMatch(/<button(?:(?!disabled)[^>])*>Apply<\/button>/)
  })

  it('allows a legacy spec when server metadata provides its default', () => {
    const markup = renderModal({ method: 'new_server_filter' }, [{
      method: 'new_server_filter', available: true, description: '', params: [], supports_causal: false,
    }])
    expect(markup).toMatch(/<button(?:(?!disabled)[^>])*>Apply<\/button>/)
  })

  it('requires a new selection when an explicit saved mode is unavailable', () => {
    const markup = renderModal({ method: 'wavelet', causality: 'causal' }, [{
      method: 'wavelet', available: true, description: '', params: [], supports: { causality: ['zero_phase'] },
    }])
    expect(markup).not.toContain('value="causal"')
    expect(markup).toContain('value="zero_phase"')
    expect(markup).toContain('The saved mode is unavailable')
    expect(markup).toMatch(/<button[^>]*disabled=""[^>]*>Apply<\/button>/)
  })

  it('blocks unavailable methods even if the saved mode is explicit', () => {
    const markup = renderModal({ method: 'removed_filter', causality: 'zero_phase' }, [])
    expect(markup).toContain('This method is unavailable')
    expect(markup).toMatch(/<button[^>]*disabled=""[^>]*>Apply<\/button>/)
  })

  it('uses the wavelet catalog and server threshold choices for wavelet packets', () => {
    const markup = renderModal({ method: 'wavelet_packet' }, [{
      method: 'wavelet_packet', available: true, description: '', supports_causal: false, params: [
        { name: 'wavelet', type: 'string', default: 'db4' },
        { name: 'mode', type: 'string', default: 'soft', choices: ['soft', 'hard', 'garrote'] },
      ],
    }])
    expect(markup).toContain('value="sym5"')
    expect(markup).toContain('value="garrote"')
  })

  it('requires a valid STL period before enabling Apply', () => {
    const stl = { method: 'stl', available: true, description: '', supports_causal: false, params: [
      { name: 'period', type: 'integer', required: true, minimum: 2 },
    ] }
    const markup = renderModal({ method: 'stl' }, [stl])
    expect(markup).toContain('Required')
    expect(markup).toMatch(/<button[^>]*disabled=""[^>]*>Apply<\/button>/)
    expect(renderModal({ method: 'stl', params: { period: 12 } }, [stl]))
      .toMatch(/<button(?:(?!disabled)[^>])*>Apply<\/button>/)
  })
})
