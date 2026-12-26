import { describe, expect, it } from 'vitest'
import {
  addWatchlistSymbol,
  moveWatchlistSymbol,
  normalizeWatchlist,
  removeWatchlistSymbol,
  withBrokerNames,
} from './watchlist'

describe('watchlist helpers', () => {
  it('keeps the spelling of names, dedupes them in any letters, and caps the list', () => {
    expect(normalizeWatchlist(['EURUSDm', 'eurusdM', ' US500.cash ', '', 7, 'XAUUSD'], 2)).toEqual(['EURUSDm', 'US500.cash'])
    expect(normalizeWatchlist({ 0: 'EURUSD' })).toEqual([])
  })

  it('adds, removes, and reorders', () => {
    const added = addWatchlistSymbol(['EURUSDm'], 'US500.cash')
    expect(added).toEqual(['EURUSDm', 'US500.cash'])
    expect(addWatchlistSymbol(added, 'eurusdm')).toEqual(added)
    expect(removeWatchlistSymbol(added, 'EURUSDm')).toEqual(['US500.cash'])
    expect(moveWatchlistSymbol(['A', 'B', 'C'], 'C', -1)).toEqual(['A', 'C', 'B'])
    expect(moveWatchlistSymbol(['A', 'B', 'C'], 'C', 1)).toEqual(['A', 'B', 'C'])
  })

  it('takes over the names of the broker', () => {
    const aliases = { eurusd: 'EURUSDm', EURUSDM: 'EURUSDm' }
    expect(withBrokerNames(['eurusd', 'BTCUSD', 'EURUSDM'], aliases)).toEqual(['EURUSDm', 'BTCUSD'])
    expect(withBrokerNames(['BTCUSD'])).toEqual(['BTCUSD'])
  })
})
