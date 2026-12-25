import { QueryClientProvider } from '@tanstack/react-query'
import { cleanup, configure, render } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { AxiosError, type InternalAxiosRequestConfig } from 'axios'
import type { ReactNode } from 'react'
import { afterEach, vi } from 'vitest'
import { api } from '../api/client'
import { createQueryClient } from '../api/queryClient'

// Node 25 and newer have a localStorage of their own, which hides the one of the page.
const { jsdom } = globalThis as unknown as { jsdom: { window: Window } }
vi.stubGlobal('localStorage', jsdom.window.localStorage)

// jsdom has no layout, but the menus ask for sizes.
vi.stubGlobal('ResizeObserver', class {
  observe() {}
  unobserve() {}
  disconnect() {}
})

// A failed search prints its reason, and not the whole page.
configure({ getElementError: (message) => new Error(message ?? '') })

export type SentRequest = {
  method: string
  path: string
  /** Query parameters and body. */
  params: Record<string, unknown>
  headers: Record<string, unknown>
}

type Answer = unknown | ((request: SentRequest) => unknown)

/** Answers with an HTTP status other than 200. */
export class Failure {
  constructor(readonly status: number, readonly data: unknown) {}
}

/** Answer the page without a server. Returns the requests that the page sends, in their order. */
export function serve(answers: Record<string, Answer>): SentRequest[] {
  const sent: SentRequest[] = []
  api.defaults.adapter = async (config: InternalAxiosRequestConfig) => {
    const request: SentRequest = {
      method: String(config.method).toUpperCase(),
      path: String(config.url),
      params: { ...config.params, ...(config.data ? JSON.parse(config.data) : {}) },
      headers: { ...config.headers },
    }
    sent.push(request)
    const answer = answers[request.path]
    const data = typeof answer === 'function' ? await answer(request) : answer
    const failed = data instanceof Failure ? data : data === undefined ? new Failure(404, { error: `No answer for ${request.path}` }) : null
    const response = { data: failed?.data ?? data, status: failed?.status ?? 200, statusText: '', headers: {}, config }
    if (config.validateStatus?.(response.status) ?? !failed) return response
    throw new AxiosError(`Request failed with status code ${response.status}`, 'ERR_BAD_REQUEST', config, null, response)
  }
  return sent
}

/** Requests to one path. */
export function sentTo(requests: SentRequest[], path: string): Record<string, unknown>[] {
  return requests.filter((request) => request.path === path).map((request) => request.params)
}

export function renderPage(ui: ReactNode) {
  const client = createQueryClient()
  const { queries, ...options } = client.getDefaultOptions()
  client.setDefaultOptions({ ...options, queries: { ...queries, retry: false } })
  const wrap = (content: ReactNode) => <QueryClientProvider client={client}>{content}</QueryClientProvider>
  const { rerender, ...page } = render(wrap(ui))
  return { ...page, client, user: userEvent.setup(), rerender: (content: ReactNode) => rerender(wrap(content)) }
}

afterEach(() => {
  cleanup()
  localStorage.clear()
})
