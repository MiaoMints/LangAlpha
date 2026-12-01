/** A-share targets on the Automations price surface. */
import { describe, it, expect } from 'vitest';
import i18n from '@/i18n';
import {
  INDEX_SYMBOLS,
  formatPriceTrigger,
  isIndexSymbol,
  priceMark,
  watchedQuote,
} from '../price';
import type { PriceTriggerConfig } from '@/types/automation';

const en = i18n.getFixedT('en-US');

function cfg(symbol: string, value = 2000): PriceTriggerConfig {
  return {
    symbol,
    conditions: [{ type: 'price_above', value }],
    retrigger: { mode: 'one_shot' },
  };
}

const CN_INDICES = [
  '000001.SH',
  '000016.SH',
  '000300.SH',
  '000688.SH',
  '000905.SH',
  '000852.SH',
  '399001.SZ',
  '399006.SZ',
  '399673.SZ',
];

describe('A-share indices in the picker', () => {
  it('offers every index the server classifies as one', () => {
    const symbols = INDEX_SYMBOLS.map((i) => i.symbol);
    for (const symbol of CN_INDICES) {
      expect(symbols).toContain(symbol);
    }
  });

  it('carries names in both scripts so search works either way', () => {
    const byName = INDEX_SYMBOLS.find((i) => i.symbol === '000300.SH');
    expect(byName?.name).toContain('CSI 300');
    expect(byName?.name).toMatch(/[\u4e00-\u9fff]/);
    const shanghai = INDEX_SYMBOLS.find((i) => i.symbol === '000001.SH');
    expect(shanghai?.name).toContain('Shanghai Composite');
    const chinext = INDEX_SYMBOLS.find((i) => i.symbol === '399006.SZ');
    expect(chinext?.name).toContain('ChiNext');
  });

  it('recognises them as indices', () => {
    for (const symbol of CN_INDICES) {
      expect(isIndexSymbol(symbol)).toBe(true);
    }
    expect(isIndexSymbol('600519.SH')).toBe(false);
  });
});

describe('currency marks', () => {
  it('shows the yuan for a mainland stock', () => {
    expect(priceMark('600519.SH', false)).toBe('\u00a5');
    expect(priceMark('000001.SZ', false)).toBe('\u00a5');
  });

  it('shows no currency for an index', () => {
    expect(priceMark('000300.SH', true)).toBe('');
    expect(priceMark('SPX', true)).toBe('');
    expect(priceMark('000001.SH', true)).toBe('');
  });

  it('keeps the dollar for a US listing', () => {
    expect(priceMark('AAPL', false)).toBe('$');
  });

  it('renders a mainland level with the yuan', () => {
    expect(formatPriceTrigger(cfg('600519.SH', 1500), en)).toBe('600519.SH > \u00a51500.00');
  });

  it('renders an index level with no currency mark', () => {
    expect(formatPriceTrigger(cfg('000300.SH', 4000), en)).toBe('000300.SH > 4000.00');
  });

  it('still renders a US level with the dollar', () => {
    expect(formatPriceTrigger(cfg('AAPL', 200), en)).toBe('AAPL > $200.00');
  });
});

describe('quote preview', () => {
  it('asks for the mainland symbol as stored, still an index flag when it is one', () => {
    expect(watchedQuote(cfg('600519.SH'))).toEqual({ symbol: '600519.SH', isIndex: false });
    expect(watchedQuote(cfg('000300.SH'))).toEqual({ symbol: '000300.SH', isIndex: true });
  });

  it('keeps the US index legacy spelling', () => {
    expect(watchedQuote(cfg('SPX'))).toEqual({ symbol: 'GSPC', isIndex: true });
  });
});
