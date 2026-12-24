# Ewaluacja orchestratora

## Konfiguracja
- Data: 24.12.2026
- Model: GPT-5.4-mini
- Narzędzie ewaluacyjne: LangSmith
- Dataset: teg-orchestrator-v1
- Test: orchestrator-evaluation-3cfbc738
- Liczba przykładów: 60
- Liczba powtórzeń: 1

## Metodologia
Przygotowano zrównoważony zbiór 60 zapytań, po 20 dla kategorii vin, diagnostics i other.

Odpowiedzi orchestratora porównano z oczekiwanymi kategoriami przy użyciu automatycznego evaluatora.
Wyniki dodatkowo zweryfikowano na podstawie zapisanych wywołań w LangSmith.

## Wyniki
| Metryka 		| Wynik |
|---|---:|
| Poprawne klasyfikacje | 60/60 |
| Accuracy 		| 100%  |
| Precision (macro) 	| 100%  |
| Recall (macro) 	| 100%  |
| F1-score (macro) 	| 1.00  |
| Error rate 		| 0%    |
| Latency P50 		| 0.93 s|
| Latency P99 		| 2.86 s|
| Input tokens 		| 11744 |
| Output tokens 	| 680   |
| Total tokens 		| 12424 |
| Total cost 		| 0.011868 USD |
| Average cost per request | 0.0001978 USD |


## Macierz pomyłek
| Expected / Predicted | vin | diagnostics | other |
|---|---:|---:|---:|
| vin | 20 | 0 | 0 |
| diagnostics | 0 | 20 | 0 |
| other | 0 | 0 | 20 |


## Wnioski
Orchestrator poprawnie sklasyfikował wszystkie zapytania
z przygotowanego zbioru ewaluacyjnego.

Wykorzystanie modelu GPT-5.4-mini pozwala na uzyskanie
wysokiej skuteczności klasyfikacji przy niewielkim
koszcie oraz krótkim czasie odpowiedzi.

## Ograniczenia
- Zbiór ewaluacyjny obejmuje 60 zrównoważonych przykładów reprezentujących trzy kategorie zapytań.
- Przeprowadzono jedno powtórzenie eksperymentu, dlatego nie oceniano zmienności wyników między uruchomieniami.
- Uzyskana skuteczność dotyczy przygotowanego zbioru i nie gwarantuje identycznych wyników dla wszystkich możliwych zapytań użytkowników.