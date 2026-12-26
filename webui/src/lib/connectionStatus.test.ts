import { describe, expect, it } from 'vitest'
import { answers } from '../test/answers'
import { connectionStatus } from './connectionStatus'

describe('the connection', () => {
  it('is what /ready says', () => {
    expect(connectionStatus(undefined, null).kind).toBe('checking')
    expect(connectionStatus(answers.ready, null)).toMatchObject({ kind: 'ok', label: 'Connected' })
  })

  it('says why MT5 cannot be used', () => {
    expect(connectionStatus(answers.not_ready, null)).toEqual({
      kind: 'mt5-not-ready',
      label: 'MT5 not ready',
      hint: 'The MT5 terminal runs, but has no connection to the broker.',
    })
    const closed = { ready: false, components: { mt5_connection: { status: 'error', error_code: 'mt5_connection_error' } } }
    expect(connectionStatus(closed, null).hint).toMatch(/^The MT5 terminal does not answer/)
  })

  it('is lost if the last question failed, whatever was answered before', () => {
    expect(connectionStatus(answers.ready, 'Network Error')).toMatchObject({
      kind: 'api-down', hint: 'Network Error. Does mtdata-webapi run?',
    })
  })
})
