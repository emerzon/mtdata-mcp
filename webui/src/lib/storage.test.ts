// @vitest-environment jsdom
import { beforeEach, describe, expect, it } from 'vitest'
import '../test/page'
import { loadJSON, loadSettings, loadText, loadTexts, saveJSON, saveSettings } from './storage'

const preset = { timeframe: 'H1', isLive: true, levels: { pivots: false, exposure: false } }

describe('stored settings', () => {
  beforeEach(() => localStorage.clear())

  it('are only what the user has changed, so that a new preset reaches everyone else', () => {
    saveSettings('settings', preset, { ...preset, levels: { pivots: true, exposure: false } })
    expect(loadJSON('settings')).toEqual({ levels: { pivots: true } })
    expect(loadSettings('settings', { ...preset, timeframe: 'H4' }))
      .toEqual({ timeframe: 'H4', isLive: true, levels: { pivots: true, exposure: false } })
    saveSettings('settings', preset, preset)
    expect(loadJSON('settings')).toEqual({})
  })

  it.each([
    ['nothing', undefined], ['broken text', '{'], ['a list', '[1]'], ['null', 'null'],
    ['other kinds of values', '{"timeframe": 5, "isLive": "yes", "levels": [true], "unknown": 1}'],
  ])('fall back to the preset for %s', (_name, text) => {
    if (text !== undefined) localStorage.setItem('settings', text)
    expect(loadSettings('settings', preset)).toEqual(preset)
  })
})

describe('stored texts', () => {
  it('are texts, whatever stands there', () => {
    saveJSON('symbols', { 0: 'EURUSD' })
    expect([loadTexts('symbols'), loadText('symbols')]).toEqual([[], ''])
    saveJSON('symbols', ['EURUSD', 5, null])
    expect(loadTexts('symbols')).toEqual(['EURUSD'])
  })
})
