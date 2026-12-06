# Liczenie palców, rozpoznawanie emocji, zamiana twarzy i rysowanie cyfr

Program pokazuje obraz z kamery (jak w lustrze) i w **lewym dolnym rogu** to, co na nim rozpoznał.
Ma cztery tryby, przełączane na ekranie:

- **Palce** — duża liczba: ile palców ktoś pokazuje przed kamerą (wyprostowane palce wszystkich
  widocznych dłoni, najwyżej dwóch, czyli 0–10; gdy nie ma dłoni, `0`);
- **Emocje** — nazwa miny rozpoznanej na twarzy i procent pewności, np. `Radość · 87%`
  (gdy nie widać twarzy: `Brak twarzy`);
- **Zamiana twarzy** — dwie osoby stojące przed kamerą widzą się na ekranie z zamienionymi
  twarzami, na żywo. Działa tylko przy **dokładnie dwóch** twarzach w kadrze;
- **Cyfry** — rysujesz cyfrę w powietrzu palcem wskazującym, a aplikacja pokazuje jej odczyt i procent pewności.

Wszystko liczą gotowe, otwarte modele — nic tu nie jest trenowane: dłonie wykrywa Google
**MediaPipe Hand Landmarker**, twarz detektor **YuNet**, a minę model **MobileFaceNet** z OpenCV Zoo;
punkty twarzy do zamiany daje Google **MediaPipe Face Landmarker**, a cyfry odczytuje **MNIST CNN**.
Program ma dwie wersje:

- **w przeglądarce** (zalecana, wszystkie tryby): mały serwer na `localhost` i strona
  w Brave albo Chromium — opis niżej;
- **w Pythonie** (okno OpenCV, tylko liczenie palców) — druga droga, opisana dalej.

## Instalacja i uruchomienie — wersja w przeglądarce (laptop: Arch Linux + Brave)

### Czego potrzeba

- Programy `git`, `python3`, `curl` (oraz `sha256sum` z pakietu `coreutils`, który jest w każdym Archu):

  ```bash
  sudo pacman -S --needed git python curl
  ```

- Przeglądarka: Brave albo Chromium (w Firefoksie strona nie była sprawdzana).
- Kamera — wbudowana wystarczy.
- Internet **tylko przy pierwszym uruchomieniu** (skrypt pobiera ok. 48 MB). Później program
  działa bez internetu. Node.js ani budowanie nie są potrzebne.

### 1. Pobranie programu (raz)

```bash
cd ~
git clone git@github.com:ksterajewicz/liczenie-palcow.git
cd liczenie-palcow
```

(Adres `git@…` wymaga klucza SSH dodanego do konta GitHub. Bez klucza:
`git clone https://github.com/ksterajewicz/liczenie-palcow.git` — przy repozytorium prywatnym
GitHub poprosi o zalogowanie.)

### 2. Uruchomienie

```bash
cd ~/liczenie-palcow
./uruchom-przegladarka.sh
```

- Za pierwszym razem skrypt pobiera bibliotekę MediaPipe (`@mediapipe/tasks-vision` 1.2.3)
  i model dłoni, pliki rozpoznawania mimiki (`onnxruntime-web` 1.31.1, detektor twarzy
  i model mimiki z OpenCV Zoo), model punktów twarzy MediaPipe z siatką twarzy (tryb Zamiana
  twarzy), model MNIST CNN do odczytu cyfr oraz krój pisma strony (Signika), sprawdza ich sumy SHA-256
  i zapisuje w `przegladarka/biblioteka/` oraz `modele/` (poza gitem). Kolejne uruchomienia
  startują od razu.
- Potem wypisuje `Strona działa:  http://localhost:8765/` i otwiera ten adres
  w domyślnej przeglądarce. Jeśli się nie otworzy — wpisz adres w Brave ręcznie.
- Serwer słucha tylko na `127.0.0.1` (nie jest widoczny w sieci).
- Inny port: `./uruchom-przegladarka.sh 9000` (adres wtedy `http://localhost:9000/`).

### 3. Zgoda na kamerę

Brave zapyta, czy `localhost:8765` może używać kamery — wybierz zezwolenie
(np. „Zezwalaj zawsze” albo „Zezwól”). Obraz z kamery pojawi się na całym oknie,
a odczyt wybranego trybu — w lewym dolnym rogu.

Obraz z kamery **nie opuszcza przeglądarki**: dłonie i twarz są rozpoznawane na laptopie,
a strona ma zablokowane połączenia z czymkolwiek poza `localhost` (patrz „Prywatność”).

### 4. Tryby i przełączanie

Tryb zmienisz przyciskiem w lewym górnym rogu albo klawiszem **1** (Palce), **2** (Emocje),
**3** (Zamiana twarzy) lub **4** (Cyfry). Do przycisków można też dojść klawiszem Tab i wybrać Enterem. Przełączenie nie przeładowuje strony i nie pyta
ponownie o kamerę.

- Naraz pracuje tylko model wybranego trybu; pozostałe czekają zatrzymane.
- Model trybu wczytuje się przy pierwszym wejściu w ten tryb (w lewym dolnym rogu widać wtedy
  „Wczytuję model…”), potem przełączanie jest natychmiastowe.
- Przeglądarka pamięta ostatnio wybrany tryb i od niego zaczyna następnym razem.

### 5. Jak pokazywać palce

Dłoń **palcami do góry**, wnętrzem albo grzbietem do kamery, cała w kadrze, w dobrym świetle,
ok. 0,5–1,5 m od kamery. Na dłoniach rysują się jasne linie i punkty — to, co widzi model —
a czubki palców policzonych jako wyprostowane są zaznaczone żółtymi krążkami. Liczba zmienia się
po ok. 3 klatkach (wygładzanie, żeby nie migotała). Gdy przez chwilę nie widać żadnej dłoni,
obok zera pojawia się podpowiedź.

### 6. Jak pokazywać minę (tryb Emocje)

Twarz **przodem do kamery**, cała w kadrze, w równym świetle (najlepiej z przodu — nie z boku
i nie zza pleców), ok. 0,4–1,5 m od kamery. Wokół twarzy, którą program opisuje, rysuje się jasna
ramka; gdy w kadrze jest kilka osób, opisywana jest największa twarz. W lewym dolnym rogu widać
nazwę miny, a obok na żółtym kaflu procent pewności, np. **Radość** i **87%**. Model rozróżnia
siedem min: Złość, Wstręt, Strach, Radość, Neutralna, Smutek, Zaskoczenie. Gdy twarzy nie widać:
**Brak twarzy**.

Etykieta jest wygładzana (średnia z 5 ostatnich pomiarów tej samej twarzy), więc zmienia się
z niewielkim opóźnieniem i nie skacze przy każdym drgnięciu.

### 7. Zamiana twarzy (dwie osoby)

Stańcie we dwoje przed kamerą, obok siebie, **twarzami przodem do kamery**, obie twarze całe
w kadrze i w równym świetle, mniej więcej w tej samej odległości od kamery. Po chwili (kilka klatek
zgodnego obrazu) każda z dwóch osób zobaczy na ekranie swoją głowę z twarzą drugiej osoby. Oczy i wnętrze
ust zostają własne — dzięki temu mruganie i mówienie wyglądają naturalnie.

W lewym dolnym rogu stoi napis **Zamiana twarzy**, a obok kafel z liczbą twarzy w kadrze:

| Na ekranie | Znaczy |
|---|---|
| żółty kafel **2**, „Twarze zamienione” | zamiana działa |
| „**Potrzebne są dwie osoby**” (kafel 0 albo 1) | w kadrze jest mniej niż dwie twarze — zwykły obraz |
| „**W kadrze mogą być tylko dwie osoby**” (kafel 3 i więcej) | ktoś trzeci wszedł w kadr — zwykły obraz, dopóki nie wyjdzie |
| „**Ustawcie twarze przodem do kamery**” | twarze są, ale zamiana wyglądałaby źle: ktoś stoi bokiem, twarz wychodzi poza kadr, twarze na siebie nachodzą albo jedna jest dużo większa (ktoś stoi dużo bliżej) — zwykły obraz |
| „Łączę twarze” | dwie twarze znalezione, zamiana włączy się za chwilę |

Zamiana wyłącza się od razu, gdy coś z tego przestaje się zgadzać, i wraca, gdy znów jest dobrze.
Tryb niczego nie zapisuje i nie wczytuje — patrz „Zamiana twarzy: jak działa i jej granice”.

### 8. Jak narysować cyfrę

W Brave naciśnij **4**. Pokaż jedną dłoń w dobrym świetle, w całości w kadrze. Rysuj cyfrę tak,
jak ma wyglądać na ekranie. Jasny pierścień wskazuje czubek palca w lustrzanym obrazie.

1. Złącz **kciuk i palec wskazujący** i przesuwaj dłoń. Pojawi się jasna kreska.
2. **Rozsuń palce**, żeby przenieść dłoń bez kreski. Złącz je ponownie, żeby dorysować kolejną.
3. **Otwórz dłoń** na około 0,3 s. Przy poprawnym śladzie pojawi się odczyt, np. **Cyfra: 7 · 96%**.
   Procent to pewność modelu dla tego śladu. Przy zbyt krótkim śladzie spróbuj narysować większą cyfrę.
4. **Zaciśnij pięść** na około 0,6 s, żeby skasować ślad i wynik. Możesz też zacząć nową cyfrę po odczycie.

Model najczęściej myli cyfry napisane tak (pomiar na 3498 cyfrach pisanych przez 14 osób, opis niżej):
**9** z zawiniętym ogonkiem czyta jako 3 — pisz 9 z prostą nóżką; **4** zamkniętą u góry jednym
ruchem czyta czasem jako 5 — rysuj 4 otwartą u góry albo dwiema kreskami; **1** z długim daszkiem czyta
jako 7 — wystarczy pionowa kreska; **7** z zaokrąglonym dołem czyta jako 2. Przesuwaj dłoń płynnie:
po nagłym skoku (np. dłoń na chwilę zniknęła z kadru) tryb przez ok. 0,7 s nie przejmuje dłoni w nowym
miejscu i podnosi pióro, żeby nie narysować przypadkowej kreski.

### 9. Zatrzymanie

Zamknij kartę i w terminalu, w którym działa skrypt, naciśnij **Ctrl+C**
(skrypt wypisze `Zatrzymano.`).

### Aktualizacja

```bash
cd ~/liczenie-palcow
git pull
./uruchom-przegladarka.sh
```

### Gdy coś nie działa

| Objaw | Co zrobić |
|---|---|
| Na stronie „**Kamera jest zajęta**” | Kamery używa inny program albo inna karta (wideorozmowa, OBS, wersja w Pythonie). Zamknij go i wybierz na stronie „Spróbuj ponownie”. Kto trzyma kamerę: `fuser -v /dev/video*` (pakiet `psmisc`). |
| „**Dostęp do kamery jest zablokowany**” | Brave zapamiętał odmowę. Kliknij ikonę po lewej stronie paska adresu (kłódka albo przekreślona kamera) → Kamera → Zezwalaj, potem na stronie „Spróbuj ponownie”. Albo wpisz `brave://settings/content/camera` (w Chromium: `chrome://settings/content/camera`), usuń `http://localhost:8765` z listy „Nie zezwalaj” i wróć na stronę. Na tej samej stronie ustawień domyślne zachowanie nie może blokować wszystkich witryn. |
| „**Nie znaleziono kamery**” | Sprawdź, czy kamera nie jest wyłączona przełącznikiem / klawiszem Fn albo zasłonką; `ls /dev/video*` powinno coś pokazać. Potem „Spróbuj ponownie”. |
| Obraz czarny albo zastygły | Brave mógł wybrać inną kamerę: ikona kamery w pasku adresu albo `brave://settings/content/camera` → wybierz kamerę wbudowaną → F5. Sprawdź, czy kamera działa w innym programie. |
| Liczba stoi na `0`, choć dłoń jest w kadrze | Za ciemno, dłoń za daleko, bokiem albo palcami w dół. Jeśli na dłoni nie rysują się linie — model jej nie widzi. |
| „**Brak twarzy**”, choć twarz jest w kadrze | Za ciemno, twarz z profilu, mocno pochylona, zasłonięta albo bardzo daleko. Jeśli wokół twarzy nie rysuje się ramka — detektor jej nie widzi. Stań przodem do kamery i do światła. |
| Mina na ekranie nie zgadza się z prawdziwą albo procent mocno faluje | Tak działa ten model — patrz „Jak rozpoznaje minę, co znaczy procent i kiedy się myli”. Pomaga równe światło z przodu, twarz na wprost i wyraźna mina. |
| „**Brak plików trybu…**” | Strona została otwarta z pliku albo innym serwerem, albo pliki tego trybu nie zostały pobrane. Uruchom `./uruchom-przegladarka.sh` i otwórz adres, który wypisze. Pozostałe tryby działają niezależnie. |
| „**Ta przeglądarka nie daje dostępu do WebGL 2**” | Tryb Zamiana twarzy rysuje kartą graficzną. W Brave: Ustawienia → System → „Używaj akceleracji grafiki, gdy jest dostępna” włączone, potem ponowne uruchomienie Brave; stan pokazuje `brave://gpu` (pozycja WebGL2). Pozostałe tryby działają bez tego. |
| Zamiana twarzy się nie włącza | Przeczytaj napis obok kafla (tabela w punkcie 7). Najczęściej: ktoś stoi bokiem albo dużo dalej od kamery, twarz częściowo poza kadrem, w tle jest trzecia twarz (także na zdjęciu, plakacie, ekranie). |
| „**Kamera działa tylko pod adresem localhost**” | Strona otwarta przez adres IP. Przeglądarki dają kamerę tylko pod `localhost` / `127.0.0.1` (albo https) — użyj adresu ze skryptu albo tunelu SSH (wariant B). |
| Brak internetu przy pierwszym uruchomieniu | Skrypt pisze „Nie udało się pobrać …” i kończy się. Niedokończony plik jest usuwany — po podłączeniu internetu uruchom skrypt jeszcze raz. |
| „Pobrany plik … ma inną sumę SHA-256” | Plik na serwerze źródłowym nie jest tym, który sprawdzono — program go nie użyje. Nie obchodź tego; zgłoś. |
| „Port 8765 jest zajęty” | Skrypt już działa w innym terminalu (wtedy po prostu otwórz adres) albo użyj innego portu: `./uruchom-przegladarka.sh 9000`. |
| Działa wolno, odczyt się spóźnia | Tryby Palce i Zamiana twarzy używają karty graficznej, a gdy się nie da — procesora (wolniej). W Brave: Ustawienia → System → „Używaj akceleracji grafiki, gdy jest dostępna” włączone. Tryb Emocje zawsze liczy na procesorze (jednym wątkiem). Zamknij inne ciężkie karty. |

### Wariant B: program na serwerze, kamera laptopa (tunel SSH)

Gdy program jest zainstalowany na innym komputerze (serwerze), a obraz ma iść z kamery laptopa:

1. Na serwerze (w katalogu programu): `./uruchom-przegladarka.sh` — serwer słucha tylko na
   `127.0.0.1` serwera.
2. Na laptopie, w osobnym terminalu:

   ```bash
   ssh -N -L 8765:127.0.0.1:8765 <użytkownik>@<serwer>
   ```

   (`<użytkownik>` i `<serwer>` — Twoje konto i adres serwera; terminal zostaje otwarty, bez znaku zachęty.)
3. Na laptopie w Brave otwórz `http://localhost:8765/`.

Strona działa wtedy w przeglądarce laptopa, więc używa **kamery laptopa**, a rozpoznawanie
dłoni i twarzy liczy się na laptopie; serwer tylko podaje pliki strony. Adres przez tunel to
`localhost`, więc przeglądarka pozwala na kamerę. Gdy port 8765 na laptopie jest zajęty:
`ssh -N -L 9000:127.0.0.1:8765 …` i adres `http://localhost:9000/`. Koniec: Ctrl+C w obu terminalach.

## Wersja w Pythonie (okno OpenCV) — druga droga

```bash
cd ~/liczenie-palcow
./uruchom.sh
```

- Za pierwszym razem skrypt tworzy środowisko `.venv` w tym katalogu i instaluje biblioteki
  z `requirements.txt` (ok. 850 MB, kilka minut), a przy pierwszym starcie programu pobiera
  model dłoni (ok. 8 MB) do `modele/`. Kolejne uruchomienia startują od razu.
- Okno pokazuje obraz z kamery i liczbę palców w lewym dolnym rogu.
- Inna kamera: `./uruchom.sh 1` (domyślnie 0 = kamera wbudowana).
- **Wyjście:** klawisz `q` albo `Esc` (okno musi być aktywne) albo zamknięcie okna.
- Gdy kamery nie da się otworzyć, program pisze to po polsku i kończy się.

Program to gotowy przykład z biblioteki **cvzone** (licencja MIT, https://github.com/cvzone/cvzone,
plik `Examples/HandTrackingExample.py`) z najmniejszymi koniecznymi poprawkami pod aktualne wersje
bibliotek; co zmieniono, opisuje nagłówek pliku `liczenie_palcow.py`.

### Tryb sprawdzający bez kamery

```bash
./uruchom.sh --obraz zdjecie.jpg
```

Liczy palce na jednym zdjęciu, wypisuje samą liczbę i kończy. Przydaje się do diagnozy:
gdy okno nie działa, można sprawdzić, czy samo liczenie działa.

### NIEPEWNE: okno pod Waylandem (Hyprland)

Tego nie dało się sprawdzić na serwerze bez ekranu i kamery (wersja w przeglądarce omija ten problem).
Biblioteka OpenCV z `pip` (opencv-python 5.1.0.95) rysuje okno przez Qt 5 i ma w sobie tylko wtyczkę
`xcb` (X11) — sprawdzone w zainstalowanej paczce: jest `cv2/qt/plugins/platforms/libqxcb.so`,
nie ma wtyczki `wayland`. Dlatego:

- `uruchom.sh` ustawia `QT_QPA_PLATFORM=xcb`, a okno otwiera się przez **XWayland**.
  W Hyprlandzie XWayland jest domyślnie włączony; gdy w konfiguracji jest
  `xwayland { enabled = false }`, okno się nie otworzy.
- Gdyby okno się nie pojawiło, sprawdź najpierw `./uruchom.sh --obraz testy/obrazy/commons_dlon_otwarta.jpg`
  (ma wypisać `5`) — wtedy problem jest tylko w oknie, nie w liczeniu.
- Kamera: OpenCV otwiera ją zwykle przez V4L2 (`/dev/video0` dla numeru 0). Gdy pisze, że nie może otworzyć
  kamery, sprawdź, czy nie używa jej inny program, albo spróbuj `./uruchom.sh 1`.

## Jak liczy palce (i kiedy się myli)

Obie wersje liczą tak samo (`liczenie_palcow.py` i `przegladarka/liczenie.js`; test sprawdza, że dają
te same liczby):

- Palec wskazujący, środkowy, serdeczny i mały: wyprostowany, gdy jego czubek jest
  **wyżej na obrazie** niż drugi staw (reguła `fingersUp` z cvzone). Dlatego dłoń trzymaj
  **palcami do góry**, wnętrzem albo grzbietem do kamery. Dłoń skierowana w dół albo
  trzymana poziomo daje złe wyniki.
- Kciuk: wyprostowany, gdy jego czubek jest dalej od nasady małego palca niż staw kciuka
  (poprawka — reguła z cvzone liczyła kciuk dobrze tylko dla jednej ręki). Wynik nie zależy
  od tego, która to ręka. Kciuk przyciśnięty luźno do dłoni bywa liczony różnie — model daje
  dla obrazu i jego odbicia nieco inne punkty, więc obie wersje liczą na klatce w odbiciu
  lustrzanym (tak jak widać ją na ekranie), żeby dawały ten sam wynik.
- Dłoń bokiem do kamery, słabe światło, ciemne tło za dłonią, dłoń częściowo poza kadrem
  albo bardzo daleko — model może jej nie wykryć albo pomylić palce.
- Wersja w przeglądarce wygładza wynik: pokazuje liczbę, która przeważa w 5 ostatnich klatkach
  (przy remisie zostaje dotychczasowa). Pojedyncza błędna klatka nie zmienia liczby.

## Jak rozpoznaje minę, co znaczy procent i kiedy się myli

Tryb Emocje to gotowy przykład OpenCV Zoo przeniesiony do przeglądarki (`przegladarka/emocje.js`,
`tryb-emocje.js`): detektor twarzy **YuNet** znajduje twarz i pięć punktów (oczy, nos, kąciki ust),
twarz jest wyrównywana do kwadratu 112×112, a model **MobileFaceNet** („Progressive Teacher”)
ocenia, do której z siedmiu min jest najbardziej podobna.

- **Procent** to pewność modelu dla pokazanej etykiety (wyjście modelu po softmaksie, średnia
  z 5 pomiarów). Mówi, jak bardzo obraz twarzy pasuje modelowi do tej miny — nie jest to „ile
  procent radości” ani zmierzona szansa, że etykieta jest prawdziwa.
- **88,27%** z karty modelu to trafność na zbiorze zdjęć RAF-DB, a nie przed kamerą w domu.
  Dla domowej kamery, własnej twarzy i spontanicznej mimiki nikt tego nie zmierzył; wyraźnie
  odegrane miny wychodzą najlepiej.
- **Najczęstsze pomyłki** (znane z badań nad takimi modelami): strach bywa brany za zaskoczenie,
  a wstręt za złość. Na siedmiu zdjęciach testowych (po jednym na minę, `testy/ZRODLA.md`) program
  podał minę zgodną z opisem zdjęcia dla trzech: radość, neutralna i zaskoczenie. Strach wziął
  za zaskoczenie, smutek za minę neutralną, wstręt (twarz z profilu) za radość, a zdjęcie złości
  wypadło na granicy: „Złość 64%” na pliku źródłowym, ale „Neutralna 81%”, gdy ten sam kadr
  przeszedł przez kompresję nagrania dla sztucznej kamery.
- **Światło, kąt, okulary.** Światło z boku albo zza pleców, twarz z profilu albo pochylona,
  okulary, ręka przy twarzy i twarz częściowo poza kadrem pogarszają wynik albo dają „Brak twarzy”.
- **Wynik jest czuły na drobiazgi.** Model ocenia twarz po wyrównaniu według pięciu punktów,
  a te zależą od tego, jak twarz ułoży się na obrazie. W pomiarach na zdjęciach testowych
  przesunięcie całego kadru o 1 piksel albo lekka kompresja obrazu zmieniały procent nawet
  o kilkanaście punktów, a przy minie „na granicy” także etykietę. Dlatego procent faluje i dlatego
  program uśrednia 5 pomiarów; pojedynczej wartości nie warto traktować dosłownie.
- **Mina to nie emocja.** Program nazywa wyraz twarzy, a nie to, co ktoś czuje. Nadaje się
  do zabawy własną mimiką w domu, nie do oceniania ludzi.

Jak klatka trafia do modelu: detektor przyjmuje obraz 640×640, więc dostaje kadr zmniejszony
do tego pola; gdy twarz wychodzi przez to mała (osoba stoi dalej), program szuka jej jeszcze raz
na wycinku kadru w pełnej rozdzielczości — punkty twarzy są wtedy dokładniejsze. Model mimiki
zawsze dostaje twarz wyciętą z pełnego kadru. Szczegóły i pomiary: nagłówek `przegladarka/emocje.js`.

## Zamiana twarzy: jak działa i jej granice

Tryb Zamiana twarzy (`przegladarka/tryb-zamiana.js`, `zamiana.js`) bierze z kamery jedną klatkę
i szuka na niej twarzy modelem **MediaPipe Face Landmarker** (do trzech twarzy — żeby zauważyć trzecią
osobę). Każda twarz to 468 punktów, które **kanoniczna siatka twarzy MediaPipe** łączy w 898 trójkątów.
Karta graficzna (WebGL 2) przenosi obraz każdego trójkąta twarzy A na ten sam trójkąt twarzy B
i odwrotnie — oczy, nos i usta trafiają w oczy, nos i usta drugiej osoby. Tło i obie twarze pochodzą
z tej samej klatki, więc nic się nie rozjeżdża.

- **Brzeg** zamienionej twarzy jest miękki: krycie spada do zera przy obrysie twarzy.
- **Oczy i wnętrze ust** zostają własne (z twarzy, na którą trafia obraz), z miękkim brzegiem.
- **Jasność i barwa** przenoszonej twarzy są dopasowywane do policzków drugiej osoby (z ograniczeniem
  siły i wygładzaniem w czasie), żeby różne światło na dwóch twarzach mniej rzucało się w oczy.
- **Ruch:** położenie twarzy jest lekko wygładzane (słabiej przy szybkim ruchu); twarze nie są
  rozpoznawane („kto jest kim”), tylko dopasowywane do poprzedniej klatki po położeniu.
- **Kiedy zwykły obraz:** 0–1 twarz, 3 i więcej twarzy, twarz bokiem (z profilu), twarz przecięta
  brzegiem kadru, twarze nachodzące na siebie, jedna twarz ponad dwa razy większa od drugiej albo zbyt
  wiele „złych” trójkątów siatki (zagięcia przy obrocie głowy). Wtedy program woli nie pokazywać nic
  niż pokazać zniekształconą twarz.

**Ograniczenia (uczciwie):**

- **Punkty twarzy nie odróżnią żywej osoby od wydruku ani od ekranu telefonu.** Zdjęcie trzymane
  przed kamerą liczy się jak twarz — także jako „trzecia osoba”, która wyłącza zamianę, albo jako druga
  osoba do zamiany. Trybu nie da się więc używać jako zabezpieczenia ani dowodu, kto stał przed kamerą.
- Naturalność zależy od światła i ustawienia: najlepiej wychodzą dwie dobrze oświetlone twarze
  o podobnej wielkości, na wprost kamery. Okulary, odblaski i broda przenoszą się razem z twarzą albo
  zostawiają widoczną granicę; bardzo różny kolor skóry lub światła korekta wyrównuje tylko częściowo.
- Płynność na laptopie (cel: co najmniej 25 klatek na sekundę przy obrazie 720p na karcie graficznej)
  i odsetek udanych prób nie były jeszcze mierzone — patrz „Do sprawdzenia na laptopie”.

**Granice trybu (prywatność):** źródłem obrazu są wyłącznie **bieżące klatki kamery** w pamięci karty
przeglądarki. Tryb nie wczytuje zdjęć ani nagrań, niczego nie zapisuje, nie eksportuje i nie wysyła;
po wyjściu z trybu tekstura z ostatnią klatką jest czyszczona. Zamiana dotyczy tylko dwóch osób,
które same stoją przed kamerą — program nie służy do podkładania twarzy osób spoza kadru.

## Jak odczytuje cyfrę

MediaPipe śledzi czubek palca wskazującego na surowym obrazie kamery. Tryb odbija współrzędną
poziomą przy zapisie punktu, dzięki czemu ślad pokrywa się z palcem w lustrze. Wygładzony ślad
jest skalowany proporcjonalnie do pola 20 × 20 pikseli i wyśrodkowany w obrazie 28 × 28.
Gotowy **MNIST CNN** odczytuje ten obraz po geście otwartej dłoni. Wagi modelu, MediaPipe i WASM
są wczytywane lokalnie, a punkty śladu i wynik istnieją w pamięci karty.

Skuteczność zależy od widoczności palców, tempa ruchu i sposobu pisania. Zacznij od czytelnego,
większego śladu, z dłonią zwróconą przodem do kamery. Wartość **99,61%** podana przez autora modelu
dotyczy zbioru testowego MNIST (cyfry pisane na papierze). Na śladach pisanych palcem/rysikiem,
przepuszczonych przez ten sam ślad i raster co na stronie (zbiór UCI „Pen-Based Recognition of
Handwritten Digits”, 3498 cyfr 14 osób spoza danych uczących), odczyt jest trafny w **96,5%**; najsłabsze
są 9 (89%), 4 (92%) oraz 1 i 7 (po ok. 95%). Przy drżeniu czubka palca rzędu 1% wysokości kadru trafność
spada do ok. 95%. Trafność gestów i śledzenia prawdziwej dłoni ocenia dopiero próba na laptopie.

## Prywatność

- Dłonie i twarz są rozpoznawane lokalnie, w przeglądarce; obraz z kamery nie jest nigdzie wysyłany
  ani zapisywany (ani zdjęcia, ani wideo). Klatka istnieje tylko w pamięci otwartej karty.
- Strona ma politykę bezpieczeństwa (Content-Security-Policy w `przegladarka/index.html`), która pozwala
  tylko na połączenia z tym samym adresem (`localhost`). Biblioteki, modele i krój pisma są pobierane
  raz przez skrypt, a przeglądarka bierze je już tylko z `localhost`.
- Biblioteka `@mediapipe/tasks-vision` (tryby Palce, Zamiana twarzy i Cyfry; wg jej README, „Privacy Notice”) próbuje wysyłać
  do Google metryki użycia (nie obraz) — co 60 s na `odml.pa.googleapis.com`. Polityka strony
  te wysyłki blokuje. Biblioteka `onnxruntime-web` (tryby Emocje i Cyfry) żadnych takich wysyłek nie ma.
- W próbie Chromium trybów Palce i Emocje żądania strony pozostały na `localhost` po pobraniu plików.
- Tryb Zamiana twarzy: obraz tylko z bieżącej klatki kamery, bez wczytywania, zapisu, eksportu
  i wysyłki obrazu (opis wyżej).
- Przeglądarka zapamiętuje tylko nazwę ostatnio wybranego trybu (`localStorage`, klucz `tryb`).

## Testy

```bash
node --test testy/*.test.mjs                       # logika JS wersji w przeglądarce
.venv/bin/python -m unittest testy.test_liczenie -v   # wersja w Pythonie na zdjęciach
```

- `testy/punkty/*.json` — punkty dłoni z 6 zdjęć testowych (zwykłych i w odbiciu lustrzanym)
  wyliczone przez MediaPipe w Pythonie oraz liczba palców z wersji w Pythonie; test JS sprawdza,
  że daje tę samą liczbę. Odtworzenie: `.venv/bin/python -m testy.zapisz_punkty`.
- Zdjęcia: `testy/obrazy/`, źródła i licencje: `testy/ZRODLA.md` (cztery z nich są tylko
  lokalnie — test Pythona pomija brakujące).
- `testy/emocje/wzorzec.json` — wzorzec dla rozpoznawania mimiki (`przegladarka/emocje.js`):
  wyniki klas gotowego przykładu OpenCV Zoo (detektor twarzy YuNet + model mimiki MobileFaceNet,
  uruchomione przez `cv2`) na 9 kadrach testowych: surowe wyjścia detektora, twarze odczytane z nich
  przez `cv2.FaceDetectorYN`, wyrównanie twarzy, wyjście modelu i prawdopodobieństwa. Test
  `testy/emocje.test.mjs` sprawdza, że JS z tych samych liczb dostaje to samo (odczyt wyjść
  detektora, wybór twarzy, wyrównanie, softmax, wygładzanie) i że przygotowanie obrazu w JS daje
  te same piksele co `cv2.resize` i `cv2.warpAffine`. Odtworzenie wzorca:
  `.venv/bin/python -m testy.zapisz_emocje --zoo KATALOG --zdjecia KATALOG` (opis w nagłówku
  skryptu; zdjęć twarzy nie ma w repozytorium — autorzy, licencje i adresy są w `testy/ZRODLA.md`).
- `testy/zamiana.test.mjs` — zamiana twarzy (`przegladarka/zamiana.js`) na stałych punktach: twarze
  testowe to kanoniczna siatka MediaPipe rzutowana na kadr, przesunięta, obrócona i przeskalowana.
  Sprawdza mapowanie trójkątów A→B i B→A, odrzucanie trójkątów o zerowym polu, odwróconych i poza
  kadrem, maskę, jedno odbicie lustrzane, logikę 0/1/2/3 twarzy, zamianę kolejności twarzy podawanych
  przez model, utratę i powrót pary, wygładzanie i dopasowanie barwy. Testy z siatką są pomijane,
  dopóki `./uruchom-przegladarka.sh --pobierz` nie pobierze `modele/canonical_face_model.obj`.
- `testy/cyfry.test.mjs` — gesty na punktach dłoni, przerwy między kreskami, lustro, raster i dane
  wejściowe modelu. Wzorce 0–9 są w `testy/cyfry/slady.json`. Testy z wagami ONNX działają po
  `./uruchom-przegladarka.sh --pobierz` i korzystają z tego samego WASM co strona; jeden z nich
  przepuszcza 100 cyfr pisanych przez 14 osób (`testy/cyfry/pendigits-100.json`, UCI, CC BY 4.0 —
  `testy/ZRODLA.md`) przez lustro, ślad i raster i wymaga co najmniej 95 trafnych (2026-12-06: 99).
- `testy/pobieranie.test.mjs` — lista plików w `uruchom-przegladarka.sh` (przypięte adresy, sumy
  SHA-256), a dla pobranych plików trybów Zamiana twarzy i Cyfry także rozmiar i suma.

### Próba całej strony w przeglądarce (2026-12-02)

Strona była sprawdzana w Chromium bez okna, ze sztuczną kamerą z pliku
(`--use-fake-device-for-media-stream --use-file-for-fake-video-capture=NAGRANIE`), sterowanym przez
protokół DevTools. Wyniki są czytane z atrybutów strony: `body[data-stan]`, `body[data-tryb]`,
`#liczba[data-liczba]`, `#emocja[data-emocja][data-procent][data-prawdopodobienstwo]`.

- **Tryb Palce:** 6 zdjęć testowych dało 0, 1, 1, 2, 4, 5; kadr bez dłoni: `0` z podpowiedzią.
- **Tryb Emocje:** 7 zdjęć, pusty kadr („Brak twarzy”) i kadr z dwiema twarzami (opisana większa).
  Na tej samej klatce (zdjętej z przeglądarki) strona i przykład w Pythonie podają tę samą minę,
  a prawdopodobieństwo różni się najwyżej o 0,0003.
- **Przełączanie:** klawisze 1 i 2, mysz, Tab + Enter, Shift+Tab + spacja; bez przeładowania strony,
  kamera pytana raz, model każdego trybu wczytywany raz, zapamiętany tryb wraca po odświeżeniu.
- **Błędy:** odmowa dostępu do kamery daje komunikat z krokami, a „Spróbuj ponownie” działa po
  przywróceniu zgody; brak plików jednego trybu daje komunikat, drugi tryb działa dalej, a gdy pliki
  wrócą, tryb wczytuje się przy następnym wejściu.
- **Sieć:** przez ponad 60 s w każdym trybie żadnego żądania poza `localhost`; w trybie Emocje żadnego
  naruszenia polityki bezpieczeństwa, w trybie Palce jedno: zablokowana wysyłka metryk MediaPipe.

Uwaga dla powtarzających próbę: Chromium traktuje nagranie MJPEG dla sztucznej kamery jak obraz
o zakresie „telewizyjnym” i rozciąga jasność. Nagranie zakodowane zwyczajnie (`yuvj420p`) dociera
do strony zmienione średnio o 4–8 poziomów jasności i model mimiki potrafi wtedy podać inną minę niż
na pliku źródłowym. Nagranie trzeba kodować w zakresie telewizyjnym
(`-vf "scale=out_range=tv:out_color_matrix=bt601,format=yuv420p" -color_range tv -strict unofficial`);
wtedy klatka różni się od źródła średnio o 1–2 poziomy. Próbkowanie `yuvj444p` daje w Chromium zieloną klatkę.

### Próba trybu Cyfry w Chromium (2026-12-06)

Chromium bez okna, sztuczna kamera z szarym kadrem, sterowanie przez protokół DevTools. Serwer nie ma
nagrania dłoni rysującej cyfrę, więc podmieniony był **tylko wynik detektora dłoni** (21 punktów dłoni
w każdej klatce: pióro, pióro w górze, otwarta dłoń, pięść); pętla kamery, gesty, ślad, raster 28 × 28,
model MNIST w WASM i ekran to prawdziwy kod strony. Wyniki czytane z `#cyfry[data-stan-cyfry]
[data-cyfra][data-procent][data-kreski][data-punkty]` i potwierdzone zrzutami.

- **Klawisz 4:** „Wczytuję modele dłoni i cyfr”, potem tryb działa; pusty kadr — „Pokaż dłoń”, 0 kresek.
- **Lustro:** pierścień czubka palca rysuje się dokładnie przy 15% i 85% szerokości ekranu (płótno śladu
  bez odbicia CSS).
- **Rysunek 7 dwiema kreskami** → „Cyfra: 7 · 98%”, 2 kreski; **pięść** po 0,6 s czyści ślad i wynik.
- **Przełączanie 1 → 2 → 3 → 4 i przycisk „Cyfry”:** ta sama kamera (bez ponownego pytania), po powrocie
  pusty ślad. **Okno 390 × 844:** cztery przyciski i tablica w kadrze, bez przewijania w bok.
- **Brak modelu** (zablokowane `mnist-cnn.onnx`): „Brak plików trybu Cyfry”; po przywróceniu
  „Spróbuj ponownie” wczytuje tryb.
- **Pomiar 100 prób** (po 10 na cyfrę, losowa kolejność): ślady 100 cyfr pisanych przez 14 osób
  (`testy/cyfry/pendigits-100.json`) odtwarzane ruchem dłoni z losową wielkością (25–45% wysokości kadru),
  miejscem, obrotem ±8°, tempem i drżeniem czubka palca 0,4% wysokości kadru, z gestem pióra między
  kreskami, otwartą dłonią do odczytu i pięścią do czyszczenia: **99/100 trafnych** (jedna pomyłka:
  9 z zawiniętym ogonkiem → 3, 73%). Mediana pewności 98%.
- **Sieć:** przez ok. 7 min w trybie Cyfry żadnego żądania poza `localhost`; brak błędów JS.

Ta próba nie sprawdza samego śledzenia dłoni przez MediaPipe na żywym obrazie (progu zbliżenia kciuka
i palca, światła, tempa) — to zostaje do sprawdzenia na laptopie.

### Do sprawdzenia na laptopie (tryb Zamiana twarzy)

Tryb Zamiana twarzy ma testy logiki bez przeglądarki (`testy/zamiana.test.mjs`); próba całej strony
w Chromium ze sztuczną kamerą jeszcze się nie odbyła (2026-12-04: wspólny slot testów serwera był zajęty,
a przebieg czekający na niego zatrzymano z braku pamięci). Naturalności i płynności nie da się ocenić
na serwerze bez kamery i karty graficznej. Na laptopie:

```bash
cd ~/liczenie-palcow
git pull
./uruchom-przegladarka.sh
```

W Brave klawisz **3**, potem:

1. **Dwie osoby przodem do kamery** — po chwili zamienione twarze; oczy i usta własne, brzeg twarzy
   bez ostrej krawędzi, kolor skóry zbliżony do szyi i czoła. Spróbujcie mrugać, mówić, ruszać głową.
2. **Trzecia osoba** wchodzi w kadr → zwykły obraz i „W kadrze mogą być tylko dwie osoby”;
   wychodzi → zamiana wraca. **Jedna osoba** wychodzi → „Potrzebne są dwie osoby”.
3. **Obrót głowy bokiem**, twarz przy brzegu kadru, jedna osoba dużo bliżej → zwykły obraz
   i „Ustawcie twarze przodem do kamery”, bez zniekształconych twarzy.
4. **Trudniejsze warunki:** światło z boku, różne odległości, okulary, broda. Proponowany cel:
   co najmniej 9 na 10 prób z dwiema twarzami przodem do kamery wygląda poprawnie.
5. **Płynność** (cel: co najmniej 25 klatek na sekundę przy kamerze 720p). Pomiar: w trybie Zamiana
   twarzy, przy działającej zamianie, F12 → Konsola i wklej:
   `const z = document.getElementById("zamiana"), a = +z.dataset.klatki; setTimeout(() => console.log((+z.dataset.klatki - a) / 10, "kl./s"), 10000);`
   — po 10 s wypisze liczbę klatek na sekundę. Na czym liczy model: w tej samej konsoli
   `document.body.dataset.silnik` (`GPU` albo `CPU`).
6. **Sieć:** F12 → Sieć — przez minutę w trybie Zamiana twarzy tylko adresy `localhost`
   (zablokowana próba wysyłki metryk MediaPipe widoczna w konsoli jest spodziewana).

### Do sprawdzenia na laptopie (tryb Cyfry)

Po pobraniu plików uruchom `./uruchom-przegladarka.sh`, otwórz stronę w Brave i naciśnij **4**.
Próba w Chromium (wyżej) sprawdziła wszystko poza prawdziwą dłonią przed kamerą: czy MediaPipe pewnie
widzi zbliżenie kciuka i palca wskazującego, czy kreska nie rwie się w trakcie, czy otwarta dłoń i pięść
działają przy Twoim świetle.

1. Sprawdź, czy jasny pierścień pokrywa się z czubkiem palca po lewej i po prawej stronie kadru.
   Narysuj 7 z poprzeczką, rozłączając palce między kreskami. Otwórz dłoń, sprawdź wynik,
   wyczyść pięścią. Zmień tryb klawiszem **1** i wróć klawiszem **4**. Powinien pojawić się pusty ślad.
2. Przygotuj 100 prób w losowej kolejności, po 10 na każdą cyfrę 0–9. Jeśli to możliwe, zmieniaj dłoń,
   tempo i oświetlenie. Dla każdej próby zapisz zamierzoną cyfrę, pierwszy wynik albo brak odczytu
   oraz ewentualny problem z gestem lub zgubieniem dłoni.
3. **Cel pilotażu to co najmniej 95 poprawnych pierwszych odczytów na 100 prób.** Zlicz wszystkie
   próby, także pomyłki, brak wyniku i utratę śledzenia. Zapisz wynik odrębnie dla każdej cyfry.
4. Przy wyniku poniżej 95 zapisz, co zawiodło: pomyłka cyfry (która z którą — porównaj ze wskazówkami
   w punkcie 8 instrukcji), kreska nie zaczyna się lub rwie (gest pióra), brak odczytu po otwarciu dłoni,
   ślad nie czyści się pięścią albo dłoń ginie. To wskaże, który próg poprawić.

## Pliki

| Plik | Co to |
|---|---|
| `uruchom-przegladarka.sh` | pobranie plików (adresy i sumy SHA-256 w skrypcie) + serwer na `127.0.0.1` |
| `przegladarka/index.html`, `styl.css`, `ikona.svg` | strona: obraz z kamery, przełącznik trybów i odczyt w lewym dolnym rogu; opis szaty graficznej w nagłówku `styl.css` |
| `przegladarka/aplikacja.js` | część wspólna: kamera, przełącznik trybów, komunikaty, pętla klatek; w nagłówku opis, jak dołożyć kolejny tryb |
| `przegladarka/tryb-palce.js` | tryb Palce: MediaPipe, rysowanie dłoni — przykład MediaPipe dla web (zmiany w nagłówku) |
| `przegladarka/liczenie.js` | liczenie palców i wygładzanie (bez przeglądarki, testowalne) |
| `przegladarka/tryb-emocje.js` | tryb Emocje: klatka z kamery, detektor twarzy i model mimiki przez onnxruntime-web |
| `przegladarka/emocje.js` | rozpoznawanie mimiki: odczyt wyjść detektora twarzy, wyrównanie twarzy, prawdopodobieństwa, wygładzanie (bez przeglądarki, testowalne) |
| `przegladarka/tryb-cyfry.js`, `cyfry.js`, `gesty-cyfr.js` | ślad palca, gesty i odczyt cyfry z rastra 28 × 28 |
| `przegladarka/model-dloni.js`, `onnx-wasm.js` | ustawienia współdzielonych bibliotek dla modeli dłoni i ONNX |
| `przegladarka/tryb-zamiana.js` | tryb Zamiana twarzy: model punktów twarzy MediaPipe i rysowanie zamiany w WebGL 2 |
| `przegladarka/zamiana.js` | zamiana twarzy: siatka, maska, para twarzy, odrzucanie złych trójkątów, dopasowanie barwy (bez przeglądarki, testowalne) |
| `uruchom.sh`, `liczenie_palcow.py`, `requirements.txt` | wersja w Pythonie |
| `modele/hand_landmarker.task` | model dłoni (pobierany, wspólny dla obu wersji; poza gitem) |
| `modele/face_detection_yunet_2023mar.onnx`, `modele/facial_expression_recognition_mobilefacenet_2022july.onnx` | detektor twarzy i model mimiki (pobierane; poza gitem) |
| `modele/face_landmarker.task`, `modele/canonical_face_model.obj` | model punktów twarzy MediaPipe i kanoniczna siatka twarzy dla trybu Zamiana twarzy (pobierane; poza gitem) |
| `modele/mnist-cnn.onnx` | model MNIST CNN do odczytu cyfr (pobierany; poza gitem) |
| `przegladarka/biblioteka/` | pobrane biblioteki: MediaPipe, `ort/` (onnxruntime-web) i `fonty/` (krój pisma) (poza gitem) |

## Pochodzenie i licencje

- Wersja w przeglądarce: oficjalny przykład MediaPipe Hand Landmarker dla web,
  https://github.com/google-ai-edge/mediapipe-samples-web (commit `776b1878bd972de5ec85f96a4588cba840f5a1cc`;
  dawny katalog `examples/hand_landmarker/js` w `google-ai-edge/mediapipe-samples` odsyła tam),
  Copyright 2026 The MediaPipe Authors, licencja **Apache-2.0** — tekst: `LICENSE-mediapipe.txt`.
  Przepisany na zwykły JS i przycięty do kamery; zmiany opisuje nagłówek `przegladarka/tryb-palce.js`.
- Biblioteka `@mediapipe/tasks-vision` 1.2.3 (npm, Apache-2.0) — pobierana przez skrypt
  z https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.2.3/, nie jest częścią repozytorium.
- Model `hand_landmarker.task` — https://huggingface.co/litert-community/MediaPipe-HandLandmarker-Full
  (Apache-2.0), pobierany, nie jest częścią repozytorium.
- Rozpoznawanie mimiki: przykład **OpenCV Zoo** `facial_expression_recognition`
  (https://github.com/opencv/opencv_zoo, rewizja `25f423d0e04c31a17254620e58febd7386da523b`, pliki `demo.py`
  i `facial_fer_model.py`; Copyright (C) 2022, Shenzhen Institute of Artificial Intelligence and Robotics
  for Society), licencja **Apache-2.0** — tekst: `LICENSE-opencv-zoo.txt` (plik `LICENSE` z katalogu
  głównego tamtego repozytorium; README przykładu odsyła do pliku w jego katalogu, którego w tej rewizji
  nie ma). Przykład używa detektora twarzy **YuNet** (`models/face_detection_yunet`, Copyright (c) 2020
  Shiqi Yu, licencja **MIT** — tekst: `LICENSE-yunet.txt`). Odczyt wyjść detektora i zmniejszanie obrazu
  przykład zostawia bibliotece OpenCV, więc są przeniesione z **OpenCV** 4.13.0 (Apache-2.0, ten sam tekst
  licencji). Przepisane na JS; co zmieniono, opisują nagłówki `przegladarka/emocje.js` i `tryb-emocje.js`.
- Modele mimiki (pobierane, nie są częścią repozytorium): `facial_expression_recognition_mobilefacenet_2022july.onnx`
  z https://huggingface.co/opencv/facial_expression_recognition (rewizja `b473270576eabddaacffd08adb4bed27b3fc54e6`,
  Apache-2.0; metoda „Progressive Teacher”, wg karty modelu 88,27% na zbiorze RAF-DB)
  i `face_detection_yunet_2023mar.onnx` z OpenCV Zoo (rewizja `eb9f4f2d4b79b58e5513b5d25d5f0243a8357bf4`, MIT).
- Biblioteka `onnxruntime-web` 1.31.1 (npm, Copyright (c) Microsoft Corporation, licencja **MIT** — tekst:
  `LICENSE-onnxruntime.txt`) — pobierana przez skrypt z https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/,
  nie jest częścią repozytorium.
- Zamiana twarzy: model **`face_landmarker.task`** (MediaPipe Face Landmarker, wariant float16/1,
  Apache-2.0 wg wydawcy, https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task)
  i **kanoniczna siatka twarzy** `canonical_face_model.obj` z repozytorium https://github.com/google-ai-edge/mediapipe
  (commit `8317ba78778738ba90a521e7e4580a2ba0129c81`, Copyright The MediaPipe Authors, Apache-2.0 —
  tekst: `LICENSE-mediapipe.txt`) — pobierane przez skrypt, nie są częścią repozytorium. Wczytanie
  modelu wzorowane na przykładzie Face Landmarker z `google-ai-edge/mediapipe-samples-web` (ten sam
  commit co tryb Palce, Apache-2.0); rysowanie zamiany w WebGL 2 jest napisane w tym repozytorium.
- Model cyfr `mnist-cnn.onnx` — `tsilva/mnist-classifier-cnn` (rewizja
  `bfe6018dd761ae5b16b485addb66f342ef466821`, MIT według karty autora). Wagi są pobierane przez skrypt.
  [Karta i pliki modelu](https://huggingface.co/tsilva/mnist-classifier-cnn/tree/main)
- Krój pisma strony: **Signika** (projekt: Anna Giedryś; Copyright 2018 The Signika Project Authors,
  https://github.com/googlefonts/Signika), licencja **SIL Open Font License 1.1** — tekst: `LICENSE-signika.txt`.
  Pobierany przez skrypt z paczki npm `@fontsource-variable/signika` 5.3.0
  (https://cdn.jsdelivr.net/npm/@fontsource-variable/signika@5.3.0/files/), nie jest częścią repozytorium.
- Wersja w Pythonie: przykład z **cvzone** (MIT, Copyright (c) 2021 Vizdx LLC) — tekst: `LICENSE-cvzone.txt`.
- Zdjęcia testowe: `testy/ZRODLA.md`.
