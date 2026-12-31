import { describe, it, expect } from 'vitest'
import { verdictPercent, verdictStyle } from './verdict'

describe('verdict', () => {
  it('shows uncertain and unknown labels as not sure, never as real', () => {
    for (const label of ['uncertain', 'something new', '']) {
      expect(verdictStyle(label).name).toBe('not sure')
      expect(verdictStyle(label).text).not.toContain('green')
      expect(verdictPercent(label, 0.5)).toBe('?')
    }
  })

  it('keeps real and fake as they were', () => {
    expect(verdictStyle('real').text).toContain('green')
    expect(verdictStyle('fake').text).toContain('red')
    expect(verdictPercent('fake', 0.974)).toBe('97%')
  })
})
