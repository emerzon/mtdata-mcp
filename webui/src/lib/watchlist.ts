/** Names stand as the user typed them, or as the broker writes them once an answer has told. */

export const WATCHLIST_STORAGE_KEY = 'mtdata.watchlist'
export const WATCHLIST_MAX = 20

/** Drops what is no name and what is there already, in whatever letters. */
export function normalizeWatchlist(value: unknown, max = WATCHLIST_MAX): string[] {
  const names = (Array.isArray(value) ? value : []).map((item) => (typeof item === 'string' ? item.trim() : ''))
  const letters = names.map((name) => name.toLowerCase())
  return names.filter((name, index) => name && letters.indexOf(letters[index]) === index).slice(0, max)
}

export function addWatchlistSymbol(list: string[], symbol: string, max = WATCHLIST_MAX): string[] {
  return normalizeWatchlist([...list, symbol], max)
}

export function removeWatchlistSymbol(list: string[], symbol: string): string[] {
  return list.filter((item) => item !== symbol)
}

export function moveWatchlistSymbol(list: string[], symbol: string, direction: -1 | 1): string[] {
  const index = list.indexOf(symbol)
  const target = index + direction
  if (index < 0 || target < 0 || target >= list.length) return list
  const copy = [...list]
  copy.splice(target, 0, ...copy.splice(index, 1))
  return copy
}

/** Replace names by those of the broker. `aliases` has them for all that were asked for in another spelling. */
export function withBrokerNames(list: string[], aliases: Record<string, string> = {}): string[] {
  return normalizeWatchlist(list.map((name) => aliases[name] ?? name))
}
