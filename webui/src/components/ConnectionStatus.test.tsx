// @vitest-environment jsdom
import { screen, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { answers } from '../test/answers'
import { Failure, renderPage, serve } from '../test/page'
import { ConnectionStatus, VersionNotice } from './ConnectionStatus'

describe('the connection in the toolbar', () => {
  it.each([
    [new Failure(503, answers.not_ready), 'MT5 not ready', /no connection to the broker/],
    [new Failure(503, '<html>Service unavailable</html>'), 'API down', /^No answer from the API\. Does mtdata-webapi run/],
    [new Failure(500, { success: false, error: 'Something broke.' }), 'API down', /^Something broke\. Does mtdata-webapi run/],
    [new Failure(401, { success: false, error: 'Missing or invalid API token.' }), 'No access', /^Missing or invalid API token\. Enter the token of the server/],
    [new Failure(403, { success: false, error: 'Remote API access requires WEBAPI_AUTH_TOKEN.' }), 'No access', /^Remote API access/],
  ])('says after %j what is wrong', async (ready, label, reason) => {
    serve({ ready })
    renderPage(<ConnectionStatus />)
    expect(await screen.findByText(label, {}, { timeout: 3000 })).toBeTruthy()
    expect(screen.getByRole('status').title).toMatch(reason)
  })
})

describe('a page and a server from different versions', () => {
  afterEach(() => vi.unstubAllEnvs())

  it.each([
    ['is told in one line', 'a1', { version: '1.0', webui_commit: 'b2' }, 1],
    ['is none if both have the same page', 'a1', { version: '1.1', webui_commit: 'a1' }, 0],
    ['stays unknown if the server runs from no checkout', 'a1', { version: '1.0' }, 0],
    ['stays unknown for a page without a build', undefined, { version: '1.0', webui_commit: 'b2' }, 0],
  ])('%s', async (_name, built, health, lines) => {
    vi.stubEnv('VITE_COMMIT', built)
    const sent = serve({ health })
    const { client } = renderPage(<VersionNotice />)
    await waitFor(() => expect(client.getQueryData(['health'])).toEqual(health))
    expect(sent).toHaveLength(1)
    await waitFor(() => expect(screen.queryAllByText(/^This page and the server come from different versions\./)).toHaveLength(lines))
  })
})
