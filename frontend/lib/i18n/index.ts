import { en, type TranslationDict } from "./en";

export type SupportedLocale = "en";

const DICTIONARIES: Record<SupportedLocale, TranslationDict> = {
  en,
};

export function getDictionary(locale: SupportedLocale = "en"): TranslationDict {
  return DICTIONARIES[locale] ?? en;
}
