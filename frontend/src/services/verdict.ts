/** One look for each verdict. An unknown label is shown as "not sure", never as real. */
export type VerdictLabel = 'real' | 'fake' | 'uncertain'

const FAKE = {
  name: 'fake', text: 'text-red-400', border: 'border-red-500', bar: 'bg-red-500',
  box: 'bg-red-900/40 border border-red-700 text-red-300',
  explain: 'This audio shows synthetic-speech artifacts.',
}
const REAL = {
  name: 'real', text: 'text-green-400', border: 'border-green-500', bar: 'bg-green-500',
  box: 'bg-green-900/40 border border-green-700 text-green-300',
  explain: 'This audio is consistent with genuine human speech.',
}
const UNSURE = {
  name: 'not sure', text: 'text-amber-300', border: 'border-amber-400', bar: 'bg-amber-400',
  box: 'bg-amber-900/40 border border-amber-700 text-amber-200',
  explain: 'We cannot tell. Do not treat this as real: check another way, such as calling back on a number you know.',
}

export const verdictStyle = (label: string) =>
  label === 'fake' ? FAKE : label === 'real' ? REAL : UNSURE

/** "97%" for a verdict, "?" when the detector cannot tell. */
export const verdictPercent = (label: string, confidence: number): string =>
  label === 'fake' || label === 'real' ? `${Math.round(confidence * 100)}%` : '?'
