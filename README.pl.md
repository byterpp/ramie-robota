# Ramię robota

[English](README.md)

Ramię robota, którego nikt nie nauczył chwytać. Doszło do tego samo, metodą prób i błędów, w symulacji. Podaj mu zabawkę, a weźmie ją z Twojej ręki. Wyrwij mu ją z chwytaka, odepchnij ramię, zrób wszystko śliskie i zobacz, co zrobi.

Działa w przeglądarce: prawdziwa fizyka (MuJoCo skompilowane do WebAssembly) i sieć neuronowa w czystym JavaScripcie.

**Pobaw się:** https://byterpp.github.io/ramie-robota/

![Ramię odkłada zabawki do skrzynki](docs/praca.jpg)

## Co można robić

- **Podać zabawkę:** złap dowolną myszką albo palcem i przytrzymaj w powietrzu. Ramię po nią sięgnie, a Twoja ręka puści, gdy poczuje chwyt.
- **Przeszkadzać:** wyrwij zabawkę, szturchnij ramię, zrób zabawki śliskie albo cztery razy cięższe.
- **Cofnąć czas:** suwak podmienia sieć na wcześniejszy etap nauki, od ślepego machania do posprzątanego stołu.
- **Czytać mu w myślach:** wykres pewności siebie to własna ocena sieci, jak dobrze jej pójdzie. Spada w chwili, gdy zaczynasz przeszkadzać.

![Zabawka podana w powietrzu](docs/podanie.jpg)

## Wyniki

| Ćwiczenia | Dostarczone w spokoju | Gdy ktoś przeszkadza |
|---|---|---|
| nic | 0% | 0% |
| 4 dni | 10% | 8% |
| 6 dni | 41% | 35% |
| 10 dni | 92% | 85% |
| 25 dni | 95% | 93% |
| 69 dni | 96% | 95% |

Jedna próba: losową zabawkę, leżącą na stole albo podaną przez rękę, trzeba w 8 sekund przenieść w losowe miejsce. Przy przeszkadzaniu ręka wyrywa zabawki, a ramię dostaje pchnięcia. Każda liczba to 2048 prób, te same dla każdego etapu.

## Jak się uczyło

| Część | Rozwiązanie |
|---|---|
| Symulacja | 8192 ramiona naraz na jednej karcie graficznej w MuJoCo Warp, ok. 200 tys. decyzji na sekundę razem z nauką |
| Algorytm | PPO napisane od zera w PyTorchu, 300 mln decyzji, czyli 69 dni ćwiczeń w 24 minuty na RTX 4070 SUPER |
| Sieć | Dwie sieci z trzema warstwami ukrytymi (256, 256, 128): jedna 50 razy na sekundę porusza siedmioma stawami i chwytakiem, druga ocenia sytuację |
| Co widzi | Kąty stawów oraz położenie, kształt i prędkość zabawki. Orientacja jest opisana tak, że sześcian obrócony o 90 stopni to ten sam sześcian |
| Różnorodność | Każda zabawka ma inny rozmiar, wagę i tarcie, więc tych ze strony sieć nigdy nie widziała |
| Przeszkody | Wyrywanie i pchnięcia dochodzą stopniowo, dopiero gdy ramię radzi sobie z tym, co już ma |
| To samo w przeglądarce | Trening i strona używają tej samej wersji MuJoCo i tego samego pliku sceny. Testy porównują każdą liczbę, którą sieć dostaje i zwraca |

### Co poszło nie tak po drodze

- **Oszukiwanie.** Na początku chwyt oznaczał „palce nie mogą się zamknąć". Ramię nauczyło się klinować palce o stół i zbierało nagrodę za nic. Teraz rozstaw palców musi się zgadzać z szerokością zabawki.
- **Zwlekanie.** Trzymanie zabawki tuż obok celu opłacało się bardziej niż skończenie. Teraz dostarczenie jest warte więcej niż wieczne czekanie.
- **Dociskanie.** Gdy polecenia dla silników się sumowały, ramię z całej siły wciskało zabawki w stół. Tam mała zmiana polecenia niczego nie zmienia, więc nigdy nie odkryło podnoszenia. Gdy polecenia liczą się od obecnej pozycji, nauczyło się podnosić w dwie minuty.
- **Liczenie na stół.** Zabawki trzymane w powietrzu pojawiły się dopiero, gdy ramię opanowało stół, więc nurkowało obok nich: w fizyce przeglądarki wzięło 26 z 60. Podawane od pierwszego dnia nowej nauki nie sprawiają kłopotu: 60 z 60.
- **Zbyt szybko.** Pierwsza dobra sieć odłożyła osiem zabawek w 13 sekund i nikt nie zdążył się włączyć. Teraz szybkie ruchy kosztują, choć dopiero gdy ramię umie już swoją pracę, a między zabawkami bierze oddech.

**Uproszczenia:** ramię wie, gdzie są zabawki, nie patrzy na nie kamerą. Następną zabawkę wybiera i chwytak nad skrzynką otwiera prosta reguła. Sięganie, chwytanie, niesienie i ratowanie się z kłopotów to sprawa sieci. Nie było sprawdzane na prawdziwym robocie.

## Uruchomienie

```
npm install
npm run dev            # serwer deweloperski
npm test               # 16 testów: sieć i cały robot z fizyką, w Node
npm run test:browser   # prawdziwa strona z prawdziwą myszką, wymaga Chrome
npm run build
```

Nauka wymaga karty NVIDIA i Pythona 3.11 lub nowszego:

```
pip install torch --index-url https://download.pytorch.org/whl/cu130
pip install -e ".[dev]"
python -m trening.train --steps 300e6 --out runs/main
python -m trening.evaluate runs/main
python -m trening.export runs/main
pytest                 # 19 testów, także fizyka z GPU kontra zwykłe MuJoCo
```

Licencja MIT. Ramię to Franka Emika Panda z [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) (Apache 2.0, zob. [NOTICE](NOTICE)), z uproszczonymi kształtami. Biblioteki: [MuJoCo](https://mujoco.org) i MuJoCo Warp (Apache 2.0), [three.js](https://threejs.org) (MIT). Krój pisma: [Nunito](https://fonts.google.com/specimen/Nunito) (OFL).
