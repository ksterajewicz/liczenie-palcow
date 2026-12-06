# Źródła zdjęć testowych

Zdjęcia służą tylko do sprawdzenia liczenia palców (`python -m unittest testy.test_liczenie`).
Pobrane 2026-11-30. Oczekiwana liczba palców w nawiasie.

| Plik | Oczekiwane | Skąd | Autor | Licencja |
|---|---|---|---|---|
| `obrazy/google_pointing_up.jpg` | 1 | https://storage.googleapis.com/mediapipe-tasks/gesture_recognizer/pointing_up.jpg (obraz testowy z oficjalnego notatnika MediaPipe gesture_recognizer: https://github.com/google-ai-edge/mediapipe-samples/blob/main/examples/gesture_recognizer/python/gesture_recognizer.ipynb); oryginał: https://pixabay.com/photos/idea-pointing-raise-hand-raise-3082824/ | wg Pixabay | Pixabay Content License (wg notatnika: „images … are from Pixabay”) |
| `obrazy/google_thumbs_up.jpg` | 1 (kciuk) | https://storage.googleapis.com/mediapipe-tasks/gesture_recognizer/thumbs_up.jpg; oryginał: https://pixabay.com/photos/thumbs-up-happy-positive-woman-2649310/ | wg Pixabay | Pixabay Content License |
| `obrazy/google_victory.jpg` | 2 | https://storage.googleapis.com/mediapipe-tasks/gesture_recognizer/victory.jpg; oryginał: https://pixabay.com/photos/epidemic-disease-coronavirus-5082474/ | wg Pixabay | Pixabay Content License |
| `obrazy/commons_cztery_palce.jpg` | 4 | wycinek (środkowa dłoń, kolumny 340–660 px, od 15 % wysokości) miniatury 960 px z https://commons.wikimedia.org/wiki/File:Protesters_raise_their_hands_with_the_four_finger_R4bia_sign_during_a_march_in_Maadi-Cairo_on_the_six_month_anniversary_of_the_violent_crackdown_against_supporters_of_ousted_President_Morsi_14-Feb-2014.jpg | Hamada Elrasam / VOA | domena publiczna (wg Wikimedia Commons) |
| `obrazy/commons_dlon_otwarta.jpg` | 5 | miniatura 960 px z https://commons.wikimedia.org/wiki/File:Left-palm.jpg | 些細な日常 (https://www.nagahitoyuki.com/) | CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0) |
| `obrazy/flickr_dwie_piesci.jpg` | 0 (dwie pięści) | https://www.flickr.com/photos/190463153@N06/50405001251 (plik: https://live.staticflickr.com/65535/50405001251_738d333612_b.jpg), znalezione przez Openverse | użytkownik Flickr 190463153@N06 | Public Domain Mark 1.0 (wg strony Flickr i Openverse) — NIEPEWNE: zdjęcie wygląda na stockowe, oznaczenie nadał wgrywający |

Odrzucone (nie ma ich w katalogu): `thumbs_down.jpg` i `hand_landmarker/woman_hands.jpg` z MediaPipe — dłoń skierowana w dół / ułożona poziomo, a reguła gotowca („czubek palca wyżej niż staw”) działa tylko dla dłoni palcami do góry; `File:Clenched_fist.jpg` z Commons — MediaPipe nie wykrywa na nim dłoni.


## Co jest w repozytorium

W repozytorium są tylko dwa zdjęcia z Wikimedia Commons (`commons_cztery_palce.jpg` — domena publiczna,
`commons_dlon_otwarta.jpg` — CC BY-SA 4.0, autor i adres w tabeli wyżej). Cztery pozostałe
(`google_*.jpg` z Pixabay i `flickr_dwie_piesci.jpg`) mają licencje, których nie potwierdzono u źródła,
więc nie są rozpowszechniane: `.gitignore` je pomija, a test pomija przypadki, dla których brakuje pliku.
Żeby mieć pełny zestaw lokalnie, pobierz je z adresów z tabeli do `testy/obrazy/`.


## Zdjęcia do trybu „Emocje” (nie ma ich w repozytorium)

Siedem zdjęć twarzy z Wikimedia Commons, po jednym na każdą minę rozpoznawaną przez model. Służą do
wyliczenia wzorca `testy/emocje/wzorzec.json` (`testy/zapisz_emocje.py`) i do prób w przeglądarce ze sztuczną
kamerą. **W repozytorium są tylko liczby z wzorca — samych zdjęć nie ma** (licencja zdjęcia to jedno,
a prawo do wizerunku osoby na zdjęciu to drugie). Pobrane 2026-12-02 jako pliki oryginalne; SHA-1 każdego
zgadzało się z podanym przez API Commons, a SHA-256 poniżej sprawdza skrypt wzorca.

| Zapisz jako | Mina na zdjęciu | Strona zdjęcia | Autor | Licencja | SHA-256 oryginału |
|---|---|---|---|---|---|
| `angry.jpg` | złość | https://commons.wikimedia.org/wiki/File:Angry_man.jpg | Emery Way (Flickr) | CC BY 2.0 | `52f81df3da796f675896ef503cfd60ec3d0906d35357a85df6e65c6cccb64136` |
| `disgust.jpg` | wstręt | https://commons.wikimedia.org/wiki/File:Disgust1.jpg | Sonya (kiwisonya, Flickr) | CC BY 2.0 | `21261fa6d4b6eebb139067475f16c95c40da40c4e6bcec985fca73667f9a6739` |
| `fearful.jpg` | strach | https://commons.wikimedia.org/wiki/File:Experiments_in_physiology._Facial_expressions;_Fear_Wellcome_L0040111.jpg | Guillaume-Benjamin-Amand Duchenne de Boulogne / Wellcome Collection | CC BY 4.0 | `a4837894b098482792ec09293a9aa0628caf90503104840e9aa709f2f18ea0ba` |
| `happy.jpg` | radość | https://commons.wikimedia.org/wiki/File:Just_a_Happy_Woman_taking_a_selfie.jpg | Kimberlydiego44 | CC BY 4.0 | `9064c2a27aa6a05451e211023b4a1464c9e49c3b3e9621473225b3c84b46b722` |
| `neutral.jpg` | neutralna | https://commons.wikimedia.org/wiki/File:Mikko_Hypp%C3%B6nen_-_2021_(cropped).jpg | Ville Erkkilä | CC BY-SA 4.0 | `ec0717bd2551daa06d4097c9a12cbfd0cc027c1ca6d78275fceb974c7adcd0d9` |
| `sad.jpg` | smutek | https://commons.wikimedia.org/wiki/File:Young_man_experiencing_immense_sadness.jpg | Ananian | CC BY-SA 3.0 | `d3c06e56b23a3196e488eb0c0a77475fe20d50df378c53a134f32dcdd95b453d` |
| `surprised.jpg` | zaskoczenie | https://commons.wikimedia.org/wiki/File:Beauty_Girl_Surprise.jpg | Paul Duke (Flickr) | CC BY-SA 2.0 | `f85871c9edda05af73db493fd5c6e78db5a3d77a6eaf62db410d7adcd78cd82a` |

Licencje: CC BY 2.0 https://creativecommons.org/licenses/by/2.0, CC BY 4.0 https://creativecommons.org/licenses/by/4.0,
CC BY-SA 2.0 https://creativecommons.org/licenses/by-sa/2.0, CC BY-SA 3.0 https://creativecommons.org/licenses/by-sa/3.0,
CC BY-SA 4.0 https://creativecommons.org/licenses/by-sa/4.0. Plik oryginalny: na stronie zdjęcia odnośnik
„Original file” (serwer Commons ogranicza tempo pobierania — między plikami trzeba odczekać kilkanaście sekund).

**Kadry testowe.** Skrypt wzorca składa z tych zdjęć kadry 1280×720 jak z kamery: szare tło (128), zdjęcie
zmniejszone do wysokości 720 px i wstawione na środku (`cv2.resize`, `INTER_AREA`). Do tego dwa kadry bez
własnego zdjęcia: `pusty` (samo szare tło — ma wyjść „Brak twarzy”) i `dwie_twarze` (`neutral` zmniejszone
do 400 px po lewej, `happy` 720 px po prawej — program ma opisać większą twarz). Opis w `CASES`
w `testy/zapisz_emocje.py`. „Mina na zdjęciu” to opis zdjęcia u źródła, nie wynik modelu: model myli się
na trzech z siedmiu (wyniki są we wzorcu, omówienie w README).

## Ślady cyfr

`cyfry/slady.json` zawiera samodzielnie ułożone współrzędne wielolinii dla cyfr 0–9 (CC0 1.0).
Test interpoluje punkty między wierzchołkami. Wzorce obejmują 1 prostą i z daszkiem, 4 otwartą
i zamkniętą oraz 7 z poprzeczką i bez. Zestaw nie zawiera zdjęć ani nagrań dłoni.

`cyfry/pendigits-100.json` — 100 cyfr (po 10 na każdą 0–9) pisanych rysikiem na tablecie przez 14 osób,
wybranych losowo (ziarno 2026) z pliku `pendigits-orig.tes` zbioru **Pen-Based Recognition of Handwritten
Digits** (E. Alpaydin, F. Alimoglu, 1998; https://archive.ics.uci.edu/dataset/81/pen+based+recognition+of+handwritten+digits,
DOI 10.24432/C5MG6K). Licencja: CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/, sprawdzona na stronie
zbioru 2026-12-06). Zmiany: tylko wybór próbek i zapis w JSON; współrzędne tabletu 0–500 bez zmian (oś y w górę).
Te same próbki posłużyły do próby trybu Cyfry w Chromium 2026-12-06 (README, „Próba trybu Cyfry w Chromium”).
