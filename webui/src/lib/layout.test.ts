import { describe, expect, it } from 'vitest'
import { resolveLayoutBreakpoint } from './layout'

describe('resolveLayoutBreakpoint', () => {
  it('maps goal reference widths', () => {
    expect(resolveLayoutBreakpoint(375)).toBe('mobile')
    expect(resolveLayoutBreakpoint(768)).toBe('tablet')
    expect(resolveLayoutBreakpoint(1440)).toBe('desktop')
  })

  it('uses 768 and 1280 as boundaries', () => {
    expect(resolveLayoutBreakpoint(767)).toBe('mobile')
    expect(resolveLayoutBreakpoint(1279)).toBe('tablet')
    expect(resolveLayoutBreakpoint(1280)).toBe('desktop')
  })
})
