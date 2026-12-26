# Optymalizacja orchestratora

## Konfiguracja
- Data: 26.12.2026
- Modele: GPT-5.4-mini, GPT-6 Luna
- Reasoning GPT-6 Luna: none
- Narzędzie ewaluacyjne: LangSmith
- Dataset podstawowy: teg-orchestrator-v1
- Dataset rozszerzony: teg-orchestrator-challenge-v1
- Liczba powtórzeń: 1 dla każdego wariantu

## Cel
Poprawienie skuteczności klasyfikacji zapytań
oraz ograniczenie kosztów działania orchestratora.

## Metodologia
Przygotowano rozszerzony zbiór 20 przypadków granicznych:
- 8 zapytań other,
- 8 zapytań diagnostics,
- 4 zapytania vin.

Przeprowadzono porównanie trzech wariantów:
1. GPT-5.4-mini z pierwotnym promptem.
2. GPT-5.4-mini z poprawionym promptem.
3. GPT-6 Luna z poprawionym promptem.

Prompt rozszerzono o dokładniejsze definicje kategorii,
reguły klasyfikacji oraz dodatkowe przykłady.

Problemem było klasyfikowanie zapytań o tunning jako diagnostykę usterek - np. dołożenie turbo do auta

Dodatkowo przeprowadzono test regresji na oryginalnym
zbiorze 60 zapytań.

## Wyniki - rozszerzony dataset
| Metryka | GPT-5.4-mini baseline | GPT-5.4-mini improved | GPT-6 Luna |
|---|---:|---:|---:|
| Poprawne klasyfikacje | 16/20 | 20/20 | 20/20 |
| Accuracy | 80% | 100% | 100% |
| Precision (macro) | 88.89% | 100% | 100% |
| Recall (macro) | 83.33% | 100% | 100% |
| F1-score (macro) | 0.8222 | 1.00 | 1.00 |
| Latency P50 (s) | 0.827 | 0.763 | 0.691 |
| Input tokens | 3975 | 7435 | 7435 |
| Output tokens | 232 | 228 | 228 |
| Total tokens | 4207 | 7663 | 7663 |
| Total cost (USD) | 0.00402525 | 0.00660225 | 0.0008575 |
| Average cost (USD) | 0.0002012625 | 0.0003301125 | 0.000042875 |

## Wyniki - podstawowy dataset
| Metryka | GPT-5.4-mini baseline | GPT-5.4-mini improved | GPT-6 Luna |
|---|---:|---:|---:|
| Poprawne klasyfikacje | 60/60 | 60/60 | 60/60 |
| Accuracy | 100% | 100% | 100% |
| Latency P50 (s) | 0.930 | 0.763 | 0.779 |
| Input tokens | 11744 | 22124 | 22124 |
| Output tokens | 680 | 680 | 680 |
| Total tokens | 12424 | 22804 | 22804 |
| Total cost (USD) | 0.011868 | 0.019653 | 0.0025524 |
| Average cost (USD) | 0.0001978 | 0.00032755 | 0.00004254 |

## Macierz pomyłek - przed poprawką
| Expected / Predicted | vin | diagnostics | other |
|---|---:|---:|---:|
| vin | 4 | 0 | 0 |
| diagnostics | 0 | 8 | 0 |
| other | 0 | 4 | 4 |

## Macierz pomyłek - po poprawce
Oba modele z poprawionym promptem uzyskały
identyczną macierz pomyłek.

| Expected / Predicted | vin | diagnostics | other |
|---|---:|---:|---:|
| vin | 4 | 0 | 0 |
| diagnostics | 0 | 8 | 0 |
| other | 0 | 0 | 8 |

## Eksperymenty LangSmith

### GPT-5.4-mini baseline
- orchestrator-evaluation-3cfbc738
- teg-orchestrator-challenge-v1-baseline-f989b236

### GPT-5.4-mini improved
- teg-orchestrator-v1-improved-342f21a0
- teg-orchestrator-challenge-v1-improved-c3f5c7e4

### GPT-6 Luna
- teg-orchestrator-v1-luna-1a468e52
- teg-orchestrator-challenge-v1-luna-22cef93b

## Wnioski
Zmiana promptu pozwoliła zwiększyć skuteczność
na rozszerzonym zbiorze z 80% do 100%,
bez pogorszenia skuteczności na zbiorze podstawowym.

Zastosowanie GPT-6 Luna pozwoliło zachować
wyniki klasyfikacji i ograniczyć koszt o około 87%
względem GPT-5.4-mini z poprawionym promptem.

Względem pierwotnego wariantu koszt klasyfikacji
na rozszerzonym zbiorze spadł o około 78.7%.

Na podstawie przeprowadzonych eksperymentów
wybrano GPT-6 Luna jako docelowy model orchestratora.

## Ograniczenia
- Rozszerzony zbiór zawiera 20 celowo dobranych
  przypadków granicznych.
- Zbiór wykorzystano podczas ulepszania promptu, dlatego stanowi zbiór rozwojowy, a nie niezależny zbiór testowy.
- Wykonano jedno powtórzenie każdego eksperymentu.
- Nie potwierdzono statystycznie różnic czasu odpowiedzi.
- Nie zmierzono oszczędności całego procesu diagnostycznego.
- Wyniki nie gwarantują poprawnej klasyfikacji wszystkich możliwych zapytań użytkowników.