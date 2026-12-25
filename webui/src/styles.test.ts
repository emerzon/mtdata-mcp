import { readFileSync } from 'node:fs'
import postcss from 'postcss'
import { expect, it } from 'vitest'

it('lets the utilities beside a class of our own win', () => {
  // Rules outside of any layer beat all utilities. The buttons Disable, Cancel and Apply once looked the same.
  const styles = postcss.parse(readFileSync(new URL('./styles.css', import.meta.url), 'utf8'))
  const outside = styles.nodes.flatMap((node) => (node.type === 'rule' ? node.selectors : []))
  expect(outside.filter((selector) => /^(\.|button|input|select|a\b)/.test(selector))).toEqual([])
})
