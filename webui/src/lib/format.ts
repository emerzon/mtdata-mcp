/** Numbers and code words as people read them. */

/** "+0.31%". A value that rounds to zero has no sign, and a missing one is a dash. */
export function formatSignedPercent(value: number | null | undefined, digits = 2): string {
  if (value == null || !Number.isFinite(value)) return '—'
  const rounded = Number(value.toFixed(digits))
  return `${rounded > 0 ? '+' : ''}${(rounded || 0).toFixed(digits)}%`
}

/** Whether a value counts as up (1), down (-1) or neither once it is rounded. */
export function direction(value: number | null | undefined, digits = 2): number {
  return Math.sign(Number((value ?? 0).toFixed(digits)))
}

/** "USD 10,012.34", with as many decimals as the currency has. */
export function formatMoney(value: number, currency = ''): string {
  try {
    return new Intl.NumberFormat('en', { style: 'currency', currency, currencyDisplay: 'code' }).format(value)
  } catch {
    return `${currency} ${value.toFixed(2)}`.trim() // no code of three letters
  }
}

/** "Tue 14:05", when something was computed or read. With the day, because the page can stay open overnight. */
export function formatMoment(at: number): string {
  return new Date(at).toLocaleString('en-GB', { weekday: 'short', hour: '2-digit', minute: '2-digit' })
}

/** "probably open" for probably_open. */
export function inWords(code: string): string {
  return code.replace(/[_-]+/g, ' ').replace(/\s+/g, ' ').trim()
}
