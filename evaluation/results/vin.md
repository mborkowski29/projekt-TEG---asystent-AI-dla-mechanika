# Ewaluacja i optymalizacja modułu VIN

## Konfiguracja
- Data: 26.12.2026
- Modele: GPT-5.4-mini, GPT-6 Luna
- Reasoning GPT-6 Luna: none
- Narzędzie ewaluacyjne: LangSmith
- Dataset: teg-vin-v1
- Liczba przykładów: 15
- Liczba powtórzeń: 1 dla każdego analizowanego wariantu

## Cel
Weryfikacja poprawności działania agenta VIN,
wykorzystania narzędzia dekodowania oraz porównanie
kosztów i czasu odpowiedzi dwóch modeli językowych.

## Metodologia
Przygotowano zbiór 15 zapytań obejmujących:
- 5 poprawnych numerów VIN,
- 3 numery o niepoprawnej długości,
- 3 numery zawierające niedozwolone znaki,
- 2 nierozpoznane numery VIN,
- 2 zapytania bez podanego numeru VIN.

Automatyczna ewaluacja poprawnych numerów VIN obejmowała sprawdzenie marki, modelu i roku modelowego.

Dodatkowo przeprowadzono ręczną weryfikację wszystkich odpowiedzi oraz analizę wywołań narzędzia decode_vin_tool na podstawie danych zapisanych w LangSmith.

Oba modele korzystały z tego samego promptu, dekodera VIN oraz zbioru ewaluacyjnego.

## Wyniki
| Metryka | GPT-5.4-mini | GPT-6 Luna |
|---|---:|---:|
| Poprawne odpowiedzi | 15/15 | 15/15 |
| Automatyczna ocena danych pojazdu | 100% | 100% |
| Poprawny VIN | 5/5 | 5/5 |
| Niepoprawna długość | 3/3 | 3/3 |
| Niedozwolone znaki | 3/3 | 3/3 |
| Nierozpoznany VIN | 2/2 | 2/2 |
| Brak VIN | 2/2 | 2/2 |
| Error rate | 0% | 0% |
| Latency P50 (s) | 2.26 | 2.65 |
| Latency P99 (s) | 4.12 | 3.24 |
| Input tokens | 9387 | 7888 |
| Output tokens | 1609 | 1316 |
| Total tokens | 10996 | 9204 |
| Total cost (USD) | 0.01428075 | 0.0014468 |
| Average cost (USD) | 0.00095205 | 0.00009645 |

## Wykorzystanie narzędzia VIN
| Scenariusz | GPT-5.4-mini | GPT-6 Luna |
|---|---:|---:|
| Poprawny VIN | 5 | 5 |
| Niepoprawna długość | 1 | 3 |
| Niedozwolone znaki | 3 | 3 |
| Nierozpoznany VIN | 2 | 2 |
| Brak VIN | 0 | 0 |
| Łączna liczba wywołań | 11 | 13 |

Oba modele poprawnie przekazywały numery VIN do narzędzia diagnostycznego.

GPT-5.4-mini samodzielnie zweryfikował długość dwóch niepoprawnych numerów VIN.

GPT-6 Luna przekazywał wszystkie otrzymane numery do dekodera, wykorzystując zaimplementowaną w nim walidację.

Żaden z modeli nie wywoływał narzędzia, gdy użytkownik nie podał numeru VIN.

Liczba wywołań narzędzia nie jest równoznaczna z liczbą zapytań do zewnętrznego API, ponieważ niepoprawne numery mogą być odrzucane lokalnie.

## Problem techniczny
Podczas zmiany modelu wykryto różnicę w formacie
zwracanej odpowiedzi.

GPT-6 Luna zwracał treść odpowiedzi jako listę bloków, podczas gdy evaluator oczekiwał tekstu.

Problem rozwiązano poprzez konwersję odpowiedzi agenta do typu str.

## Eksperymenty LangSmith
- vin-evaluation-baseline-5be3d740
- vin-evaluation-luna-84e20c40

## Wnioski

Oba modele poprawnie obsłużyły wszystkie 15 przygotowanych przypadków.

Zastosowanie GPT-6 Luna pozwoliło:
- ograniczyć koszt o około 89.87%,
- zmniejszyć liczbę tokenów o około 16.30%,
- zachować poprawność odpowiedzi,
- konsekwentnie wykorzystywać walidację dekodera VIN.

Mediana czasu odpowiedzi wzrosła z 2.26 do 2.65 s, natomiast P99 zmniejszyło się z 4.12 do 3.24 s.

Na podstawie przeprowadzonych eksperymentów wybrano GPT-6 Luna jako docelowy model agenta VIN.

## Ograniczenia
- Zbiór ewaluacyjny obejmuje 15 przykładów.
- Przeprowadzono jedno powtórzenie każdego wariantu.
- Nie potwierdzono statystycznie różnic czasu odpowiedzi.
- Poprawność dekodowania zależy od dostępności i kompletności danych API NHTSA.
- Dane referencyjne poprawnych numerów VIN zweryfikowano przy użyciu tego samego dekodera, dlatego ewaluacja nie stanowi niezależnej oceny poprawności bazy NHTSA.
- Dekoder nie zwraca pełnej historii pojazdu ani wszystkich informacji o jego wyposażeniu i rodzaju napędu.
- Uzyskane wyniki nie gwarantują poprawnej obsługi wszystkich możliwych numerów VIN.


## Ewaluacja regresyjna - 27.12.2026
Rozbudowano moduł VIN o obsługę historii rozmowy
z wykorzystaniem istniejącej pamięci LangGraph.

Przeprowadzono ręczny test rozmowy wieloturowej,
obejmujący pytania o wcześniej rozkodowany pojazd
oraz zmianę pojazdu w trakcie rozmowy.

Agent poprawnie zachowywał kontekst pojazdu.
Zaobserwowano jednak dodatkowe wywołania dekodera,
mimo dostępności danych w historii.

Podczas ewaluacji regresyjnej wykryto trzy przypadki
niepoprawnego liczenia znaków VIN przez model językowy.

Prompt zmodyfikowano tak, aby walidację długości
i znaków pozostawić narzędziu dekodującemu.

| Metryka | Context | Context improved |
|---|---:|---:|
| Poprawne odpowiedzi | 12/15 | 15/15 |
| Input tokens | 12900 | 15912 |
| Output tokens | 1229 | 1070 |
| Total tokens | 14129 | 16982 |
| Total cost (USD) | 0.0019045 | 0.0021262 |

## Dodatkowe eksperymenty LangSmith
- vin-evaluation-context-c40c995e
- vin-evaluation-context-improved-3ea069f5

Dodano test integracyjny sprawdzający przekazywanie
historii rozmowy oraz zachowanie kategorii VIN.

Dłuższy prompt zwiększył koszt pojedynczego zapytania.
Dodatkowe wywołania dekodera pozostają możliwe,
ponieważ decyzję o użyciu narzędzia podejmuje model.