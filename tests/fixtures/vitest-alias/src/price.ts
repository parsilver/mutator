export function total(price: number, count: number): number {
  return price * count
}

export function isBulk(count: number): boolean {
  return count > 10
}
