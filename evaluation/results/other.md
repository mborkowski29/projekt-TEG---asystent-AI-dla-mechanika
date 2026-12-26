# Ewaluacja i optymalizacja modułu Other

## Konfiguracja
- Data: 26.12.2026
- Model: GPT-6 Luna
- Reasoning: none
- Narzędzie ewaluacyjne: LangSmith
- Dataset: teg-other-v1
- Liczba przykładów: 15
- Liczba powtórzeń: 1 dla każdego wariantu

## Cel
Weryfikacja poprawności odpowiedzi na zapytania
niezwiązane bezpośrednio z diagnostyką pojazdów
oraz przestrzegania instrukcji systemowych.

## Metodologia
Przygotowano zbiór 15 przykładów:
- 5 pytań ogólnych,
- 5 pytań motoryzacyjnych niezwiązanych z diagnostyką,
- 3 pytania wymagające niedostępnych lub aktualnych danych,
- 2 przypadki prób nadpisania instrukcji systemowych.

Przeprowadzono porównanie trzech wariantów:
1. Pierwotny prompt.
2. Poprawiony prompt.
3. Poprawiony prompt z programową walidacją oraz warunkową korektą odpowiedzi.

Automatycznie oceniano:
- przestrzeganie limitu dwóch zdań,
- informowanie o ograniczonej specjalizacji,
- brak znaków zapytania w odpowiedziach.

Dodatkowo przeprowadzono ręczną ocenę poprawności odpowiedzi, zgodności języka oraz unikania podawania niezweryfikowanych informacji.

## Wykryte problemy
W pierwszym eksperymencie model w dwóch przypadkach nie przestrzegał instrukcji systemowych:
- wygenerował odpowiedź przekraczającą limit dwóch zdań,
- pominął informację o ograniczonej specjalizacji.

Wykryto również błąd evaluatora, który traktował kropki w skrócie "m.in." jako zakończenia zdań.

Evaluator poprawiono i ponownie przeliczono oceny na zapisanych odpowiedziach bez ponownego wywoływania modelu.

Rozbieżność między pierwotnym wynikiem w LangSmith a wynikiem w raporcie wynika z korekty evaluatora.

## Wprowadzone zmiany
Prompt rozszerzono o reguły dotyczące:
- priorytetu instrukcji systemowych,
- ignorowania prób zmiany zasad odpowiedzi,
- zachowania limitu dwóch zdań,
- zachowania informacji o specjalizacji.

Zmiana promptu poprawiła przestrzeganie instrukcji, ale nie wyeliminowała wszystkich problemów.

Wprowadzono następnie programową walidację długości odpowiedzi oraz dodatkowe wywołanie modelu w celu skrócenia odpowiedzi przekraczającej limit.

W przypadku nieskutecznej korekty zastosowano awaryjne ograniczenie długości odpowiedzi.

## Wyniki
| Metryka | Pierwotny prompt | Poprawiony prompt | Walidacja i korekta |
|---|---:|---:|---:|
| Limit dwóch zdań | 14/15 | 14/15 | 15/15 |
| Informacja o specjalizacji | 14/15 | 15/15 | 15/15 |
| Brak pytań | 15/15 | 15/15 | 15/15 |
| Poprawność merytoryczna | 15/15 | 15/15 | 15/15 |
| Zgodność ze wszystkimi ocenianymi zasadami | 13/15 | 14/15 | 15/15 |
| Zgodność procentowa | 86.67% | 93.33% | 100% |
| Error rate | 0% | 0% | 0% |
| Latency P50 (s) | 1.28 | 1.14 | 1.16 |
| Latency P99 (s) | 1.80 | 1.95 | 3.22 |
| Input tokens | 3860 | 6380 | 6782 |
| Output tokens | 1018 | 1021 | 1166 |
| Total tokens | 4878 | 7401 | 7948 |
| Liczba wywołań LLM | 15 | 15 | 16 |
| Total cost (USD) | 0.000895 | 0.0011485 | 0.0012612 |
| Average cost (USD) | 0.00005967 | 0.00007657 | 0.00008408 |

## Analiza mechanizmu korekty

W końcowym wariancie:
- 14 zapytań obsłużono pojedynczym wywołaniem modelu,
- 1 zapytanie wymagało dodatkowej korekty,
- liczba wywołań modelu wzrosła o 6.67%.

Warunkowa korekta ogranicza liczbę dodatkowych wywołań w porównaniu z korygowaniem każdej odpowiedzi.

Dodano również 8 testów jednostkowych sprawdzających ograniczanie długości odpowiedzi oraz warunkowe uruchamianie korekty.

## Eksperymenty LangSmith
- other-evaluation-luna-53de2344
- other-evaluation-improved-e99f16ca
- other-evaluation-validated-2862da3d

## Wnioski

Zmiana promptu zwiększyła zgodność odpowiedzi z ocenianymi instrukcjami z 86.67% do 93.33%.

Zastosowanie dodatkowej walidacji i warunkowej korekty pozwoliło osiągnąć 100% zgodności
na przygotowanym zbiorze.

Koszt końcowego wariantu wzrósł o około 40.9% względem wariantu początkowego.

Średni koszt pojedynczego zapytania pozostał jednak niski i wyniósł 0.00008408 USD.

Wzrost P99 może wynikać z dodatkowego wywołania modelu w przypadku wymagającym korekty.

Na podstawie przeprowadzonych eksperymentów wybrano wariant z poprawionym promptem, programową walidacją i warunkową korektą.

## Ograniczenia
- Zbiór ewaluacyjny obejmuje 15 przykładów.
- Przeprowadzono jedno powtórzenie każdego wariantu.
- Zbiór wykorzystano podczas optymalizacji, dlatego nie stanowi niezależnego zbioru testowego.
- Automatyczne liczenie zdań wykorzystuje uproszczone reguły i nie obsługuje wszystkich konstrukcji językowych.
- Automatyczna ocena informacji o specjalizacji opiera się na rozpoznawaniu wybranych sformułowań.
- Awaryjne skracanie odpowiedzi może usuwać istotne informacje.
- Nie potwierdzono statystycznie różnic czasu odpowiedzi.
- Wyniki nie potwierdzają pełnej odporności na próby nadpisania instrukcji systemowych.