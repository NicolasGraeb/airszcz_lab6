# Lab 6 — Uczenie ze wzmocnieniem

## 1. Środowisko

Zaimplementowałem własne środowisko Gymnasium **DungeonEnv** — loch na siatce 10×10. Agent porusza się po planszy (4 akcje), zbiera klucz, otwiera drzwi i dociera do celu. Na mapie są ściany, pułapki, lawa oraz wróg patrolujący co drugi krok agenta. Obserwacja to tensor `(10, 10, 5)`; dla Q-learningu używam skompresowanego indeksu stanu. Ten sam układ planszy przy treningu i teście zapewnia `prebuild_maps()` (cache po `map_id`). Limit epizodu: 250 kroków.

**Legenda `render()`:** A — agent; G — cel; K — klucz; D — drzwi; # — ściana; ^ — pułapka; ~ — lawa; E — wróg (puste pole); ! — wróg na innym polu; . — puste pole.

## 2. Model i trening

Główny algorytm to **DQN** w PyTorch (sieć `QNetwork` w `dqn_agent.py`, skrypt treningowy `train_dqn.py`). Wejście to obserwacja `(10, 10, 5)` z DungeonEnv; sieć ma dwie warstwy konwolucyjne (32 i 64 filtry, jądro 3×3, padding 1), ReLU, spłaszczenie do wektora 6400, warstwę liniową 256 z ReLU oraz wyjście na 4 akcje ruchu. Uczę parę sieci policy i target (kopia wag co 500 kroków uczenia), optymalizator Adam (lr = 1×10⁻³), stratę MSE między Q a celem Bellmana z dyskontem γ = 0,99.

Bufor doświadczeń ma pojemność 50 000 przejść; mini-batch 64; uczenie co 4 kroki środowiska, gdy bufor jest pełny. Eksploracja ε-greedy: start ε = 1,0, minimum 0,05, mnożnik po epizodzie 0,9995. Domyślny trening to 5000 epizodów na 40 wcześniej zbudowanych mapach (`prebuild_maps`), w każdym epizodzie `map_id = epizod mod 40`; limit kroków na epizod wynosi 250 (zgodnie z limitem środowiska). Checkpoint zapisuję jako `results/dqn_checkpoint.pt`.

Alternatywnie mam **Q-learning tabularny** na skompresowanym, rzadkim indeksie stanu (`q_learning_agent.py`) — bez sieci neuronowej, tylko tabela Q; to prostszy wariant porównawczy na CPU.

## 3. Wyniki

Checkpoint DQN był wytrenowany, ale **nie opanował jeszcze questu** — poniżej moje rzeczywiste wyniki ewaluacji (nie sukces algorytmu).

**Epizod demonstracyjny:** nagroda −18,00, 250 kroków, sukces: nie (brak klucza i otwartych drzwi przy limicie kroków).

**Test 100 epizodów** (`results/dqn_metrics.json`): średnia nagroda −35,14, odchylenie standardowe 18,04, wskaźnik sukcesu 0%.
