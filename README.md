# projekt-TEG---asystent-AI-dla-mechanika

Celem projektu jest stworzenie asystenta wykorzystującego sztuczną inteligencję do wspomagania diagnostyki usterek samochodowych.
Aplikacja na podstawie informacji o pojeździe, opisanych objawów oraz kodów błędów będzie proponowała potencjalne przyczyny usterek, kolejne kroki diagnostyczne oraz możliwe sposoby naprawy.

#Problem
Diagnostyka usterek samochodowych bez wieloletniego doświadczenia jest czasochłonna, wymaga robienia researchu w kilku źródłach, nie zawsze rozwiązania dla tych samych objawów pomagają uporać się z problemem. 
Projekt ma na celu usprawnienie wykonywania diagnostyki i napraw i stać się źródłem wiedzy motoryzacyjnej.

#Funkcjonalności
- wprowadzenie informacji o pojeździe
- identyfikacja pojazdu przez VIN
- analiza objawów 
- interpretacja kodów błędów
- proponowanie czynności diagnostycznych
- korzystanie z bazy wiedzy motoryzacyjnej
- wybór modelu AI (GPT vs Claude) oraz tryb dyskusji botów
- sugerowanie rozwiązań, linkowanie filmów z poradnikami



#Planowane technologie:
- Python
- OpenAI API
- Anthropic API
- OpenRouter API
- LangChain
- LangGraph
- LangSmith
- SQLite
- ChromaDB


Planowane techniki:
- Prompt engineering
- Structured output
- RAG
- Tool calling
- Multi-agent


System wykorzystuje mały i tani model językowy jako orchestrator, który rozpoznaje typ zadania i przekierowuje je do odpowiedniego modułu.

Jeśli użytkownik chce sprawdzić pojazd po numerze VIN, system uruchamia moduł dekodowania VIN i pobiera podstawowe informacje o pojeździe.

Jeśli użytkownik opisuje usterkę, system uruchamia moduł diagnostyczny, który analizuje objawy, kody błędów oraz korzysta z bazy wiedzy motoryzacyjnej.

Następnie wynik jest przekazywany do dwóch modeli — GPT i Claude — które analizują odpowiedź i w trybie dyskusji wzajemnie ją weryfikują. Na końcu system zwraca użytkownikowi wspólną odpowiedź końcową.






OpenRouter udostępnia API kompatybilne z OpenAI, dzięki czemu można korzystać z klasy ChatOpenAI dostępnej w bibliotece LangChain również do komunikacji z modelem Claude.

Zmiana nie wpływa na planowaną architekturę aplikacji i nie wymaga instalacji dodatkowych bibliotek.

Dodatkowo ustawiono parametr max_tokens=1024 w celu ograniczenia długości odpowiedzi oraz kosztów zapytań.




## Testy komunikacji z modelami

- `test_openai.py` – test komunikacji z GPT.
- `test_openrouter.py` – test komunikacji z Claude przez OpenRouter.

06.12.2026 – oba testy komunikacji zakończone powodzeniem.




### Zmiana założeń architektury

Zdecydowaliśmy się ograniczyć dyskusję pomiędzy modelami GPT i Claude wyłącznie do modułu diagnostycznego.

W przypadku dekodowania VIN dane pochodzą z zewnętrznych źródeł, dlatego dodatkowa dyskusja modeli nie jest konieczna.

Zmiana ma na celu ograniczenie kosztów wykorzystania API, skrócenie czasu odpowiedzi oraz uproszczenie architektury aplikacji.



###Moduł diagnostyczny i jego baza wiedzy

Moduł diagnostyczny wykorzystuje agenta AI wyposażonego w dwa narzędzia umożliwiające pozyskiwanie informacji:

SQLite – baza kodów błędów DTC, umożliwiająca wyszukiwanie informacji o błędach z uwzględnieniem producenta pojazdu.

ChromaDB – wektorowa baza wiedzy wykorzystywana w mechanizmie RAG do wyszukiwania informacji o objawach, możliwych przyczynach usterek oraz sposobach ich diagnostyki.

Agent samodzielnie wybiera odpowiednie narzędzie na podstawie zapytania użytkownika.
Zastosowanie dwóch różnych baz danych wynika z charakteru przechowywanych informacji. SQLite umożliwia dokładne wyszukiwanie kodów błędów, natomiast ChromaDB pozwala na wyszukiwanie semantyczne w dokumentach zawierających wiedzę motoryzacyjną.

Do generowania embeddingów wykorzystano model text-embedding-3-small. Baza wektorowa jest przechowywana lokalnie, dzięki czemu nie ma konieczności ponownego generowania embeddingów wszystkich dokumentów przy każdym uruchomieniu aplikacji.

