import { expect, test } from 'vitest'
import { isBulk, total } from '@/price'

test('multiplies the price by the count', () => {
  expect(document.title).toBe('ready')
  expect(total(3, 2)).toBe(6)
})

test('calls a large count bulk', () => {
  expect(isBulk(50)).toBe(true)
})
