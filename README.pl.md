# Reality or Illusion: wykrywanie zmian na płytkach PCB

*English version: [README.md](README.md)*

Dla każdej pary zdjęć płytki PCB (referencyjne i zapytanie; zbiór MPI-PCB zmodyfikowany przez organizatorów)
program wyznacza, **gdzie płytka fizycznie się zmieniła** (`change_mask`, we współrzędnych zapytania) oraz
**czy się zmieniła** (`has_change`). Zmiany, które tylko wyglądają na prawdziwe, muszą być ignorowane: inny punkt
widzenia/homografia, oświetlenie, odblaski i syntetyczne szare przesłony.

Klasyczne widzenie komputerowe, wyłącznie na CPU (OpenCV + NumPy), bez trenowania. Około 15–25 s na parę, bo każde
zapytanie jest dodatkowo porównywane z 3 podobnymi zdjęciami niezmodyfikowanej płytki pobranymi z puli (zob.
„Dodatkowe referencje”).

**Pełne wyjaśnienie:** [`docs/Reality_or_Illusion_explained.pdf`](docs/Reality_or_Illusion_explained.pdf), 29 stron
(po angielsku) opisujących ideę, każdy etap potoku (z odwołaniami do plików i funkcji), metodę ewaluacji i wyniki.
Można go odtworzyć skryptami `docs/make_figures.py` i `docs/build_explainer.py` (wymaga `docs/requirements.txt`).

## Szybki start

Dane organizatorów nie są w tym repozytorium. Ich folder należy umieścić jako `REalityOrIlusion/` (z
`inputs.json`, `ground_truth.json`, `pairs/`, `ground_truth/`) obok `predict.py`.

```bash
uv venv && uv pip install -r requirements.txt
# bez uv: python3 -m venv .venv && .venv/bin/pip install -r requirements.txt

# predykcja (zapisuje predictions/<id>/{change_mask,valid_mask}.png i predictions/predictions.json)
.venv/bin/python predict.py --data REalityOrIlusion --inputs REalityOrIlusion/inputs.json --out predictions

# opcjonalnie: panele diagnostyczne 2x2 (zapytanie | wyrównana referencja | wynik | predykcja vs prawda)
.venv/bin/python predict.py --data REalityOrIlusion --inputs REalityOrIlusion/inputs.json --out predictions \
    --debug --gt REalityOrIlusion/ground_truth.json

# ocena względem etykiet
.venv/bin/python evaluate.py --data REalityOrIlusion --pred predictions

# pula dodatkowych referencji (zdecydowanie zalecana; bez niej potok używa tylko jednej referencji)
python3 -I tools/fetch.py --cache data_cache/mpi_pcb --sample 300 --sample-pattern "original_aligned/train/good/*" --seed 2028
.venv/bin/python -I tools/build_ref_pool.py --cache data_cache/mpi_pcb --out data_cache/ref_pool.npz \
    --exclude-pool tools/pools/test_good.txt --exclude-pool tools/pools/val_good.txt --exclude-pool tools/pools/corrupt.txt

# testy
.venv/bin/pytest --cov=roi
```

Dla ukrytego zbioru (jury) wystarczy wskazać go w `--data` i `--inputs`. Ścieżki z manifestu są liczone względem
`--data`.

## Demo na żywo

Mała lokalna aplikacja webowa: wgrywasz zdjęcie oryginalnej płytki i późniejsze zdjęcie (albo wybierasz jeden z
trzech dołączonych przykładów), widzisz każdy krok potoku w chwili, gdy zostaje policzony, i dostajesz werdykt
z maską zmian.

```bash
.venv/bin/python demo/app.py                    # otwórz http://127.0.0.1:8000
.venv/bin/python demo/app.py --host 0.0.0.0     # dostępne z innych urządzeń w tej samej sieci
```

Każda karta kroku zawiera wyjaśnienie prostym językiem, najważniejsze liczby i obrazy:
1. nałożenie po wyrównaniu;
2. obszar porównywalny;
3. normalizacja kolorów;
4. model paralaksy;
5. pobrane zdjęcia referencyjne;
6. wynik zmiany (change score);
7. każdy kandydat (blob) z wynikami testów;
8. werdykt, a dla przykładów także klucz odpowiedzi.

Pod spodem `roi/trace.py` uruchamia dokładnie ten sam kod co `predict.py`. Test sprawdza, że maska i werdykt z
demo są identyczne z wynikiem `process_pair()`. `demo/app.py` (Flask) przesyła kroki przez server-sent events i
wykonuje jedną analizę naraz, około 15 s na parę. Wgrane zdjęcia są przetwarzane w pamięci i skalowane do
szerokości 2048 px. Dołączone przykłady to wygenerowane pary walidacyjne z publicznych danych MPI-PCB.

## Jak to działa

Referencja i zapytanie to **dwa różne zdjęcia** płytki, a nie jedno zdjęcie ponownie zniekształcone. Wysokie
elementy (złącza, kondensatory, radiator) przesuwają się na skutek paralaksy, a boczne ścianki i cienie układów
scalonych wyglądają inaczej. Dlatego zwykła różnica pikseli jest bezużyteczna. Potok (`roi/pipeline.py`):

1. **Wyrównanie** (`align.py`): SIFT + test proporcji Lowe’a + homografia RANSAC na obrazach wyrównanych CLAHE
   w rozdzielczości 1024 px. Jeśli zgodnych dopasowań (inlierów) jest mniej niż 40 (prześwietlone lub rozmyte
   zapytania), dopasowanie jest powtarzane z 20 000 cech o niższym kontraście i zostaje lepszy wynik. Nieprawdopodobne
   dopasowania (róg przesunięty o ponad 40% przekątnej albo skrajna zmiana skali) są odrzucane. Następnie
   doprecyzowanie ECC (odrzucane, jeśli przesuwa obraz o ponad 8 px). Referencja jest przekształcana do współrzędnych
   zapytania.
2. **Obszar porównywalny** (`validity.py`): zasięg przekształconej referencji, minus czarne wypełnienie po
   homografii (ciemne piksele połączone z krawędzią), minus **syntetyczne przesłony**: duże, idealnie płaskie, mało
   nasycone, prostokątne obszary. Duże przepalone **odblaski** są wyłączone z dowodów zmiany.
3. **Normalizacja kolorów** (`photometric.py`), używana tylko przez test „gołej płytki” oparty na kolorze:
   - referencja dostaje balans bieli (jej najjaśniejsze mało nasycone piksele, czyli naklejki i lut, stają się
     szare), bo niektóre zdjęcia referencyjne mają naturalnie ciepłą dominantę;
   - kolory zapytania są dopasowywane do niej histogramem w każdym kanale, co usuwa dominanty barwne, zmiany
     kontrastu i gammy;
   - mapa wzmocnienia o niskiej częstotliwości usuwa gradienty jasności.
4. **Model paralaksy** (`parallax.py`, płaszczyzna + paralaksa). Po wyrównaniu płaszczyzny płytki punkt na innej
   wysokości przesuwa się wzdłuż prostej przechodzącej przez jeden punkt, **epipol**:
   `x_ref − x_query ≈ γ·(x·e_w − e_xy)`, gdzie tylko γ zależy od wysokości.
   - Zbierane są wzajemne dopasowania SIFT między zapytaniem a przekształconą referencją, których płaszczyzna nie
     wyjaśnia (resztkowe przesunięcie 4–120 px).
   - RANSAC i metoda najmniejszych kwadratów na ich prostych dają epipol. Percentyle γ wyznaczają zakres
     przesunięć, ograniczony do 1,25× przesunięć faktycznie zmierzonych. Źle uwarunkowany epipol nie może więc
     ekstrapolować do przesunięć, których nikt nie zmierzył.
   - Jeśli zgodnych dopasowań jest mniej niż 20 (albo mniej niż 40% wszystkich), para przechodzi na wyszukiwanie
     w kwadracie ±16 px. Obecnie dotyczy to 4 z 16 par.
5. **Dodatkowe referencje** (`refpool.py`). Niezmodyfikowane zdjęcia z MPI-PCB pokazują płytkę z wielu punktów
   widzenia i w wielu oświetleniach, więc cień lub widok wysokiego elementu, którego jedna referencja nie wyjaśnia,
   na innym zdjęciu bywa zupełnie normalny.
   - Zapytanie jest przekształcane do wspólnego układu zbioru danych i zamieniane w wyrównaną miniaturę, odporną na
     zmiany koloru, kontrastu i gammy.
   - Z puli 279 niezmodyfikowanych zdjęć `train/good` pobierane są 3 najbardziej podobne. Pula wyklucza wszystkie
     zdjęcia walidacyjne i testowe oraz niemal-duplikaty (podobieństwo > 0,9).
   - Każde pobrane zdjęcie jest wyrównywane do zapytania tak samo jak dostarczona referencja.
   - Wynik zmiany piksela to **minimum po wszystkich referencjach**: fragment liczy się jako zmieniony tylko wtedy,
     gdy żadne niezmodyfikowane zdjęcie go nie wyjaśnia, a żadne niezmodyfikowane zdjęcie nie zawiera prawdziwej
     modyfikacji.
6. **Wynik zmiany** (`diff.py`), w połowie rozdzielczości:
   - wyrównanie ostrości (rozmycie ostrzejszego obrazu), usunięcie gradientów oświetlenia (L / lokalna średnia,
     a/b minus lokalna średnia);
   - łączne niepodobieństwo fragmentów `(1 − ZNCC)/2 + w_L·|ΔL̄| + w_c·|Δab̄|`. ZNCC opisuje teksturę i jest
     niezależne od jasności i kontrastu; składniki średnich opisują wygląd (czarny układ na zielonej płytce jest
     płaski na obu zdjęciach);
   - każdy piksel sprawdza tylko przesunięcia dozwolone przez jego pasmo paralaksy: wąski klin wzdłuż kierunku
     paralaksy w zakresie przesunięć, plus koło ±3 px na błąd wyrównania. Odbywa się to kafelkami, więc liczone są
     tylko osiągalne przesunięcia;
   - fragment liczy się jako zmieniony, jeśli **zawartości któregokolwiek z obrazów nie da się wyjaśnić** drugim
     w obrębie tego pasma (`direction_combine="max"`). Starsza reguła („min”, oba kierunki muszą zawieść) psuje
     się przy długich zakresach: goła płytka wokół dodanego układu zawsze znajduje gołą płytkę w pobliżu, więc
     zmiana znika. Pokazuje to `tests/test_diff.py`.
7. **Bloby** (`postprocess.py`): próg (0,8) → domknięcie → **otwarcie z r=15 px**, które usuwa cienkie pasy wzdłuż
   krawędzi elementów. Każdy pozostały komponent musi następnie:
   - być **zwarty** (proporcje ≤ 2,5, wypełnienie ≥ 0,5, 2k–30k px²);
   - być **izolowaną anomalią**: jego średni wynik jest co najmniej o 0,45 wyższy niż w pierścieniu wokół;
   - **różnić się materiałem**: udział gołej zielonej płytki (odcień 25–100, nasycenie ≥ 40, na obrazach po
     normalizacji kolorów) różni się o co najmniej 0,5 między obrazami. Element jest obecny na jednym zdjęciu i
     nieobecny na drugim; paralaksa miesza ten sam element i płytkę na obu.

   Wszystkie rozmiary są skalowane skalą widoku zapytania (z homografii), gdy różni się ona od 1 o ponad 5%, żeby
   oddalone ujęcia nie traciły układów.
8. `has_change` = najsilniejszy zachowany blob (pole × kontrast pierścienia) wynosi co najmniej 2000.

Wszystkie progi są w `roi/config.py`. `tune.py` porównuje warianty i przeszukuje siatkę progów na jednym lub kilku
oznaczonych zbiorach (deweloperski plus walidacyjny), oceniając pary równolegle. Odmawia działania na zbiorze
testowym (hold-out).

## Wyniki

`evaluate.py` ocenia piksele tylko wewnątrz `valid_mask` z prawdy. Organizatorzy nie opublikowali jeszcze
metryki, więc F1/IoU pikseli plus dokładność `has_change` to nasze przypuszczenie. Są trzy zbiory:
- **deweloperski:** 16 oznaczonych par od organizatorów;
- **walidacyjny:** 48 wygenerowanych par, używanych do wyboru ulepszeń (`tools/make_holdout.py --prefix val`);
- **testowy:** 32 wygenerowane pary ze zdjęć nigdy nieużytych przy rozwoju ani walidacji, oceniane tylko w celu
  zmierzenia końcowego potoku (zob. sekcję o hold-out poniżej).

| obecny potok | deweloperski (16) | walidacyjny (48) | **testowy (32)** |
|---|---|---|---|
| dokładność `has_change` | 0,938 | 0,938 | **0,906** (29/32) |
| precyzja / czułość `has_change` | 1,00 / 0,90 | 0,97 / 0,93 | 0,95 / 0,90 |
| F1 / IoU pikseli (micro) | 0,660 / 0,492 | 0,609 / 0,437 | **0,637 / 0,468** |
| F1 / IoU pikseli (macro, pary ze zmianą) | 0,612 / 0,485 | 0,601 / — | **0,590 / 0,461** |

Wszystkie trzy zbiory są zgodne, więc te liczby oddają to, czego można się spodziewać na podobnych, niewidzianych
zdjęciach. W zbiorze deweloperskim kilka par bez zmiany może mieć swoje zdjęcie źródłowe w puli referencji (ich
źródła są nieznane), dlatego wiarygodną miarą są zbiory walidacyjny i testowy. Tam każde zdjęcie źródłowe jest
wykluczone z puli po nazwie pliku, co potwierdziło sprawdzenie wycieku para po parze.

**Porównanie z artykułem autorów zbioru** (de Oliveira i in., 2023: IoU 0,677, F segmentacji 0,811 z głębokimi
autoenkoderami trenowanymi na 1518 zdjęciach): ich liczby dotyczą 6 wycinków, z których każdy zawiera modyfikację,
na zarejestrowanych zdjęciach bez syntetycznych zaburzeń, z **najlepszym progiem wybranym na samym zbiorze
testowym**. Nasze dotyczą całych obrazów, łącznie z parami bez zmian, z syntetycznymi zniekształceniami,
dominantami barwnymi, rozmyciem i przesłonami, a progi są ustalone wcześniej na walidacji. Bazowa metoda PaDiM z
tamtego artykułu osiągnęła IoU 0,507 w ich protokole.

Jak zmieniał się wynik na zbiorze deweloperskim: zwykła różnica pikseli dała F1 0,03 → ZNCC z wyszukiwaniem
przesunięć 0,03 → plus składniki wyglądu 0,15 → plus kontrast pierścienia 0,29 → plus test materiału płytki 0,34 →
plus wyszukiwanie ograniczone paralaksą 0,375.

Rundy 2 i 3 wybierano na zbiorach deweloperskim i walidacyjnym (64 pary, progi dostrajane osobno dla każdego
wariantu):

| krok | F1 pikseli (micro / macro) | `has_change` |
|---|---|---|
| potok z paralaksą (początek rundy 2) | 0,278 / 0,324 | 0,719 |
| + dopasowanie kolorów (histogram + gradient) | 0,343 / 0,372 | 0,797 |
| + odporne wyrównanie (ponowienie, test wiarygodności) | 0,356 / 0,372 | 0,812 |
| + rozmiary blobów zależne od skali | 0,359 / 0,396 | 0,828 |
| + balans bieli referencji, szerszy zakres koloru płytki | 0,349 / 0,413 | 0,844 |
| **+ 3 dodatkowe referencje z puli niezmodyfikowanych zdjęć (runda 3)** | **0,621 / 0,604** | **0,938** |
| (+ 6 dodatkowych referencji zamiast 3) | 0,596 / 0,581 | 0,938 |

Wpływ wyszukiwania z paralaksą (runda 1, zbiór deweloperski, progi dostrajane osobno dla każdego wariantu):

| wyszukiwanie | F1 micro | F1 macro | dokładność `has_change` |
|---|---|---|---|
| kwadrat ±16 px, reguła „min” | 0,323 | 0,361 | 0,875 |
| pasmo paralaksy, reguła „min” | 0,272 | 0,242 | 0,875 |
| pasmo paralaksy (stały zakres), reguła „max” | 0,355 | 0,388 | 0,875 |
| **pasmo paralaksy (model γ, ograniczony), reguła „max”** | **0,375** | **0,397** | **0,875** |

## Ewaluacja na niewidzianych zdjęciach (hold-out)

Wszystkie progi i decyzje projektowe powstały na 16 oznaczonych parach. Sprawdzian leave-one-pair-out wybiera
identyczne progi we wszystkich 16 podziałach, więc samo strojenie nie jest dopasowane do konkretnych par. Ten
sprawdzian nie mierzy jednak **przeuczenia projektu**: decyzji podjętych na podstawie błędów na tych samych parach.
Żeby to zmierzyć, zbudowaliśmy zbiór hold-out z 32 nowych par i jednokrotnie oceniliśmy na nim **zamrożony** potok.

Jak powstaje zbiór hold-out (`tools/`, odtwarzalny przy tym samym ziarnie):
1. `fetch.py` pobiera tylko potrzebne pliki z publicznego archiwum MPI-PCB (Zenodo 8213098, CC BY 4.0) przez
   zapytania HTTP range, do `data_cache/`.
2. `identify_sources.py` ustala, z których zmodyfikowanych zdjęć mogły powstać pary organizatorów. Wyklucza
   wszystkich kandydatów z top 3 (28 z 55), zostawiając 27 niewidzianych zmodyfikowanych zdjęć. Niezmodyfikowane
   zdjęcia to losowe obrazy z `train/good`, sprawdzone pod kątem duplikatów oznaczonych referencji.
3. `make_holdout.py` buduje pary tak jak organizatorzy:
   - referencja to niezmodyfikowane zdjęcie;
   - zapytanie jest zniekształcane perspektywicznie, ma zmieniony kolor/kontrast/gammę, dostaje gradient jasności,
     czasem jest rozmyte, a czasem częściowo zasłonięte szarym prostokątem;
   - maska zmian to maska źródłowa (w MPI-PCB odwrócona) przekształcona w ten sam sposób;
   - zakresy zaburzeń **zmierzono na 16 oznaczonych parach**;
   - 8 par na kategorię; `sources_audit.json` zapisuje źródła i parametry każdej pary.

```bash
python3 -I tools/fetch.py --cache data_cache/mpi_pcb --pattern "original_aligned/test/defect/*" \
    --pattern "original_aligned/ground_truth/defect/*mask2.jpg"
python3 -I tools/fetch.py --cache data_cache/mpi_pcb --sample 48 --sample-pattern "original_aligned/train/good/*" --seed 2026
.venv/bin/python -I tools/identify_sources.py data_cache/mpi_pcb
.venv/bin/python -I tools/make_holdout.py --cache data_cache/mpi_pcb --out holdout --seed 7 --per-category 8 \
    --good-pool tools/pools/test_good.txt
.venv/bin/python predict.py --data holdout --inputs holdout/inputs.json --out predictions_holdout
.venv/bin/python evaluate.py --data holdout --pred predictions_holdout
```

Zbiór testowy był oceniany raz po każdej rundzie: po rundzie 1 (co ujawniło przeuczenie projektu), po rundzie 2 i
po rundzie 3. Żadna runda nie była na nim strojona; rundy 2 i 3 powstały wyłącznie na zbiorach deweloperskim i
walidacyjnym.

| zbiór testowy (32 niewidziane pary) | runda 1 | runda 2 | **runda 3 (końcowa)** |
|---|---|---|---|
| dokładność `has_change` | 0,750 | 0,750 | **0,906** (29/32; 95% CI ≈ 0,76–0,97) |
| precyzja / czułość `has_change` | 0,77 / 0,85 | 0,75 / 0,90 | 0,95 / 0,90 |
| F1 / IoU pikseli (micro) | 0,269 / 0,155 | 0,355 / 0,215 | **0,637 / 0,468** |
| F1 / IoU pikseli (macro, pary ze zmianą) | 0,296 / 0,215 | 0,414 / 0,295 | **0,590 / 0,461** |
| IoU maski porównywalności | 0,966 | 0,968 | 0,968 |

| kategoria testowa (końcowo) | n | dokładność `has_change` | F1 micro |
|---|---|---|---|
| physical_change | 8 | 1,00 | 0,68 |
| apparent_change | 8 | 0,88 | n/d |
| limited_visibility | 8 | 0,88 | 0,54 |
| physical_and_apparent | 8 | 0,88 | 0,65 |

**Jak to czytać:** runda 2 poprawiła lokalizację, ale nie odpowiedź tak/nie. Pozostałe błędy to fałszywe alarmy
od cieni i wysokich elementów, których jedna referencja nie wyjaśnia. Dodatkowe referencje z rundy 3 naprawiają
właśnie to: na walidacji liczba fałszywie dodatnich pikseli spada o około 84%, co pozwala też obniżyć próg i
znaleźć więcej z każdej prawdziwej zmiany. Pobrane referencje są zapisywane dla każdej pary (`extra_refs` w
`predictions.json`); sprawdzenie wycieku nie znalazło żadnej ze zbiorów walidacyjnego ani testowego.

Zastrzeżenia: generator przybliża zaburzenia organizatorów, więc prawdziwy zbiór jury może być łatwiejszy albo
trudniejszy. W MPI-PCB istnieją tylko dwa układy modyfikacji, więc hold-out sprawdza nowe zdjęcia i zaburzenia,
a nie nowe rodzaje zmian. Par testowych nie wolno używać do strojenia, inaczej przestają mierzyć uogólnianie.
Zbiór testowy oglądano już trzy razy; kolejna runda zmian powinna być sprawdzona na świeżo wygenerowanym zbiorze
testowym (zostało tylko 7 nieużytych zmodyfikowanych zdjęć, więc część trzeba by użyć ponownie z nowymi
zaburzeniami).

Zbiór walidacyjny (do decyzji projektowych; nie ma wspólnych zdjęć ze zbiorem testowym):

```bash
python3 -I tools/fetch.py --cache data_cache/mpi_pcb --sample 90 --sample-pattern "original_aligned/train/good/*" --seed 2027
.venv/bin/python -I tools/make_holdout.py --cache data_cache/mpi_pcb --out validation --seed 11 --per-category 12 \
    --prefix val --good-pool tools/pools/val_good.txt --defect-pool any --exclude-audit holdout/sources_audit.json
.venv/bin/python tune.py --data REalityOrIlusion --data validation --variant "" --variant "scale_aware_sizes=false"
```

`tools/pools/` przypina pulę zdjęć każdego zbioru, więc dodanie zdjęć do cache nigdy nie zmienia istniejącego
zbioru.

## Wypróbowane i odrzucone

- **Adaptacyjny model koloru płytki dla każdego zdjęcia** zamiast stałego zakresu zielonego/turkusowego odcienia w
  teście „goła płytka tylko na jednym zdjęciu”. Używał balansu bieli, chromatyczności i względnej jasności, a
  płytkę wybierał jako najbardziej zielony klaster k-means, doprecyzowany odpornym przycinaniem Mahalanobisa.
  Radzi sobie z dominantami barwnymi na danych syntetycznych, ale na prawdziwych zdjęciach zalicza do płytki
  wyblakłe wierzchy układów. W całym potoku obniżył F1 pikseli o połowę (0,375 → 0,178), więc został stały zakres.
- **Dzielenie złączonych blobów** wieloskalowym otwarciem: z 6 układów zgubionych przez złączenie z sąsiadem
  czysto oddzielił się tylko 1. Fragmenty dużych fałszywych obszarów (kondensator, radiator) przechodziły
  wszystkie testy, więc metoda znalazła 2 układy więcej, ale dodała 6 fałszywych blobów, bez zysku w F1 pikseli.
- **Weryfikacja tekstury na poziomie bloba** (czy tekstura wysokich częstotliwości bloba pojawia się w pobliżu na
  drugim obrazie?): prawdziwe i fałszywe bloby wypadają podobnie (mediana ZNCC 0,20 wobec 0,23), więc nie da się
  ich rozdzielić.
- **Zapytanie po dopasowaniu kolorów w wyniku zmiany** (a nie tylko w teście płytki): gorzej (cel 0,895 wobec
  0,949).
- **Suma wyników blobów dla `has_change`** (zamiast najsilniejszego bloba): neutralna ogólnie; pomogła na zbiorze
  deweloperskim, zaszkodziła na walidacji.
- **Mierzenie różnicy płytki w zerodowanym rdzeniu bloba** (`board_core_erode_px`, domyślnie 0): 8–12 px daje
  `has_change` 15/16 zamiast 14/16, ale F1 pikseli spada do 0,346. Warto włączyć, jeśli oficjalna metryka okaże się
  wyłącznie na poziomie obrazu.

## Znane ograniczenia

- **Pula dodatkowych referencji pochodzi z tego samego publicznego zbioru co pary jury.** Zasady hackathonu na to
  pozwalają (tylko niezmodyfikowane zdjęcia `train/good`), ale jeśli zdjęcie źródłowe pary jury trafi do puli, ta
  para staje się łatwiejsza. Zbiory walidacyjny i testowy wykluczają swoje źródła, więc ich wyniki nie są tym
  dotknięte.
- **Szybkość:** około 15–25 s na parę (3 dodatkowe wyrównania i przebiegi oceny). `ref_pool_k=0` daje potok z
  jedną referencją, około 5–7 s na parę.
- **Bez puli** (brak `data_cache/ref_pool.npz`) potok wypisuje ostrzeżenie i używa jednej referencji, z
  dokładnością rundy 2.
- Pozostałe błędy to m.in. skrajnie oddalone ujęcia, samozasłanianie bardzo wysokich elementów i zmiany w
  większości ukryte pod przesłoną.
- Zmiana przewodu jest cienka, więc otwarcie usuwające pasy celowo ją pomija.
- Wygenerowane zbiory walidacyjny i testowy przybliżają zaburzenia organizatorów; zbiór jury może być łatwiejszy
  albo trudniejszy.

## Struktura

```
roi/        config, io, align, photometric, refpool, parallax, validity, diff, postprocess, pipeline,
            metrics, evaluation, trace, debug
predict.py  evaluate.py  tune.py
demo/       aplikacja webowa demo (app.py, static/, examples/)
docs/       PDF z pełnym wyjaśnieniem i skrypty, które go budują
tools/      remote_zip, fetch, identify_sources, make_holdout (generowanie zbiorów walidacyjnego/testowego),
            build_ref_pool (pula dodatkowych referencji), pools/
tests/      testy syntetyczne wyrównania/przesłon/kształtu, dopasowanie kolorów i balans bieli, dopasowanie
            epipola i geometria pasma, równoważność wyszukiwania kwadrat-pasmo, spójność generatora, metryki,
            I/O, ślad demo i aplikacja webowa
```

Dane: MPI-PCB Dataset, de Oliveira, Nassu, Wehrmeister (2023), CC BY 4.0. Zob. `REalityOrIlusion/SOURCE.txt`.
