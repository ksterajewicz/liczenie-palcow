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
