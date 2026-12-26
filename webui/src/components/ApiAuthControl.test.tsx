// @vitest-environment jsdom
import { screen, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it } from 'vitest'
import { api, setApiToken } from '../api/client'
import { renderPage } from '../test/page'
import { ApiAuthControl } from './ApiAuthControl'

afterEach(() => setApiToken(''))

describe('token of the server', () => {
  it('is sent with all requests, and never stands on the page', async () => {
    const { user, container } = renderPage(<ApiAuthControl />)
    await user.click(screen.getByRole('button', { name: 'Auth' }))
    await user.type(screen.getByLabelText('API token'), 'secret{Enter}')
    await waitFor(() => expect(screen.getByRole('button', { name: 'Auth ✓' })).toBeTruthy())
    expect(api.defaults.headers.common.Authorization).toBe('Bearer secret')
    expect(container.innerHTML).not.toContain('secret')
    await user.click(screen.getByRole('button', { name: 'Auth ✓' }))
    expect(screen.getByLabelText<HTMLInputElement>('API token').value).toBe('')
    await user.click(screen.getByRole('button', { name: 'Clear' }))
    await waitFor(() => expect(api.defaults.headers.common.Authorization).toBeUndefined())
  })
})
