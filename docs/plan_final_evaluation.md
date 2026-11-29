# Plan – Finale Evaluation der Detektionsverfahren

> Stand: 2026-11-29 · Status: umgesetzt (`dataset_eval/final_eval.py`, synthetisch getestet), Lauf mit echten Bildern vor Ort offen

## Ziel

Alle Hellfeld-Verfahren zur Porendetektion (klassische Verfahren und U-Net) auf zurückgehaltenen
Testbildern mit Ground-Truth-Masken vergleichen. Bewertet wird, **wie gut ein Verfahren Poren
findet** – was danach für die Anwendung als irrelevant aussortiert wird, ist ein anderes Thema.

Das Training des U-Net ist ausgelagert; in diesem Projekt wird nicht mehr trainiert. Die
Evaluation am Ende von `dataset_eval/train_unet.py` (Pixel-Dice auf den Validierungsbildern, die
auch Epoche und Schwelle auswählen) ist dafür kein Ersatz.

Neues, eigenes Skript (nicht als Modus in `dataset_eval/evaluate.py`).

## Testdaten

```
test/
  images/
    intern/     eigene, selbst gelabelte Bilder
    extern/     Bilder aus dem Internet
  masks/
    intern/     gleicher Dateiname wie das Bild (Endung darf abweichen)
    extern/
```

- Die Bilder sind ein Split aus den Trainingsdaten, zeigen **nur Gefüge mit Poren** (kein Maßstab,
  kein Einbettmittel, kein Probenrand).
- **Gruppen automatisch:** jeder Unterordner von `images/` ist eine Gruppe. Zusätzlich immer die
  Gruppe **`merged`** = alle Bilder zusammen.
- Bild und Maske werden über den Dateinamen im gleichen Unterordner gepaart.

## Verfahren

### Entschieden

- **Ziel des Vergleichs:** bewerten, wie gut jedes Verfahren ist, und sich am Ende für das beste
  entscheiden.
- **Abgrenzung:** Zum Verfahren gehört alles, worin es sich von den anderen unterscheidet – das
  läuft mit. Was später für jedes Verfahren gleich wäre, bleibt draußen:
  - **mit:** Preprocessing, Detektor mit seinen Werten, ein Filter, der zur Config gehört
    (z. B. `color_filter`, `contrast_filter`),
  - **draußen:** Probenstufe (ROI, Maßstab, Frame – Testbilder zeigen nur Gefüge) und die
    Relevanzfilter der Anwendung (`min_diameter`, `scratch`, `compactness`, `roundness`, …).
- **U-Net:** Netz (`weights.pt`) + Eingabe wie zum Modell gehörig (0..1, Normierung aus
  `model.yaml`) + Kacheln und Fenster wie in der Pipeline + Schwelle aus `model.yaml`
  (`threshold: auto`, wird hier nicht neu gesucht). Jedes Modell ist ein eigenes Verfahren.
- **Zählen:** Connected Components mit **`connectivity: 8`**, fest und für alle Verfahren und die
  GT-Masken gleich (filtert nichts, gruppiert nur Pixel zu Poren; Porosität und Pixel-F1 hängen
  nicht davon ab, Auswertungen 3 und 4 brauchen es). Alle Hellfeld-Configs nutzen heute schon 8.

- **Auswahl:** automatisch alle `config*.yaml` aus dem Config-Ordner, der in der Eval-Config steht
  (z. B. `configs/hellfeld/`; vor Ort auf einen anderen Ordner umstellbar). Spaltenname = Dateiname
  ohne `config_`. Relief (`configs/relief/`) ist nicht dabei – braucht ein Höhenbild.
- **Immer aus**, auch wenn sie in einer Config stehen: `mask_steps` (`open`, `close`, `fill_holes`)
  und die Poren-ändernden `label_steps` (`min_size`, `merge_close`, `split_touching`).

- **Filter, die mitlaufen:** Liste der erlaubten `label_steps` in der Eval-Config,
  `keep_label_steps: [color_filter, contrast_filter]`. Alles andere wird entfernt (auch neue,
  unbekannte Schritte); `pore_properties` (nur Messen) bleibt immer. Das Skript schreibt ins Log,
  was es je Config entfernt hat.

## Auswertungen

Jede Auswertung gibt es für jede Gruppe (`intern`, `extern`, `merged`): in den Excel-Dateien als
**ein Sheet je Gruppe**, bei den PNG-Plots als **ein Ordner je Gruppe**. Diagramme in Excel sind
**native Excel-Diagramme** (Reihen lassen sich anklicken und löschen bzw. ausblenden), eine Reihe
je Verfahren, alle Verfahren in einem Diagramm.

### 1. `porosity.xlsx` – gesamte Porosität

- Zeile je Bild: Bildname, **True Porosity**, **Detected Porosity** je Verfahren (eine Spalte je
  Verfahren). Porosität = Porenfläche / Bildfläche (ganzes Bild) in %.
- Je Verfahren (Tabelle rechts neben den Daten, darunter das Diagramm):
  - **mittlerer Fehler pro Bild mit Vorzeichen** (Detected − True, Prozentpunkte) und seine
    **Standardabweichung**,
  - Ausgleichsgerade (lineare Regression): **Steigung**, **Achsenabschnitt**, **R²**.
- Diagramm: Streudiagramm Detected über True, je Verfahren eine Reihe mit **linearer Trendlinie**,
  dazu die Ideallinie **y = x** als eigene Reihe.
- Hinweis: Porosität allein kann Fehler verdecken (zu viel und zu wenig gefundene Fläche heben sich
  auf); R² allein täuscht (immer doppelt erkannt → R² = 1) – deshalb Steigung, Achsenabschnitt,
  mittlerer Fehler und die Auswertungen 2–4.

### 2. `pixel_f1.xlsx` – pixelweiser F1 pro Bild

- Zeile je Bild: pixelweiser F1 je Verfahren, F1 = 2·TP / (2·TP + FP + FN).
- Sonderfall: Maske ohne Pore **und** nichts erkannt → **F1 = 1**; Maske ohne Pore, aber etwas
  erkannt → F1 = 0.
- Je Verfahren: **Median-F1** über alle Bilder der Gruppe.
- Diagramm: Histogramm, x = F1-Klassen in **0,05-Schritten** (20 Klassen von 0 bis 1),
  y = **Anzahl der Bilder** (absolute Häufigkeit, nicht in Prozent).

### 3. `recall_precision_size.xlsx` – Recall und Precision über dem Äquivalentdurchmesser

- Poren als Objekte. Erkannte Pore und GT-Pore sind dieselbe ab **IoU ≥ 0,5** (höchstens ein
  Partner je Pore; Wert in der Eval-Config).
- Äquivalentdurchmesser d = √(4·A/π) in **px**.
- Klassen: **`[0, 5, 10, 20, 50, 100]` px**, letzte Klasse offen (≥ 100).
- Recall je Klasse: gefundene / alle GT-Poren (Größe der **GT-Pore**).
  Precision je Klasse: richtige / alle erkannten Poren (Größe der **erkannten Pore**).
- **Alle Poren der Gruppe zusammen** (gepoolt, wie bisher `report.size_class_table`), kein
  Mittelwert über Bilder.
- Tabelle je Verfahren und Klasse mit den **Anzahlen**: GT-Poren, gefunden, Recall, erkannte
  Poren, richtig, Precision.
- Zwei Diagramme (Liniendiagramm mit Markern, x = Klassen, y = 0..1), je mit allen Verfahren:
  **Recall über Durchmesser** und **Precision über Durchmesser**.

### 4. `area_error/<Gruppe>/` – Flächenfehler gefundener Poren (PNG)

- Zweck: sehen, ob ein Verfahren gefundene Poren **systematisch über- oder unterschätzt**.
- Ein PNG je Verfahren und Gruppe, mit matplotlib, **aussehen wie bisher**
  `6_area_error_over_size` (`report._area_error`, Projektstil `STYLE` / `COLORS`):
  - Punkte: jede gematchte Pore, x = Äquivalentdurchmesser der GT-Pore in px (log),
    y = Fläche erkannt / Fläche GT − 1 in %,
  - Linie: **Median in 10 Gruppen** (Quantile auf log-Durchmesser), Nulllinie,
    y-Achse auf das 1.–99. Perzentil begrenzt.
- Hinweise: nur gematchte Poren (IoU ≥ 0,5) → Flächenfehler liegt zwangsläufig zwischen −50 % und
  +100 %, starke Fehler fallen als „nicht gefunden“ heraus (zusammen mit dem Recall aus 3 lesen).
  Bei kleinen Poren sind große Prozentfehler normal (1 px Rand macht viel aus).

## Skript und Eval-Config

Skript `dataset_eval/final_eval.py`, Settings `dataset_eval/final_eval_config.yaml` (relative Pfade
ab dem Ordner der Config):

```yaml
data:
  images: ../test/images        # Unterordner = Gruppen (intern, extern, …)
  masks: ../test/masks          # gleiche Unterordner, gleicher Dateiname
  mask_threshold: 127           # Grauwert darüber = Pore
methods: ../configs/hellfeld    # alle config*.yaml darin werden bewertet
keep_label_steps: [color_filter, contrast_filter]
match_iou: 0.5
size_classes_px: [0, 5, 10, 20, 50, 100]
output: ../test/evaluation      # Ergebnisse
```

Fest im Skript: `connectivity: 8`, F1-Klassen in 0,05-Schritten, 10 Mediangruppen.

Ausgabe:

```
test/evaluation/
  porosity.xlsx
  pixel_f1.xlsx
  recall_precision_size.xlsx
  area_error/intern/  area_error/extern/  area_error/merged/
```

## Ablauf

- Jedes Verfahren läuft einmal durch die Pipeline über alle Testbilder; alle vier Auswertungen
  nutzen dieses Ergebnis.
- Pipeline-Ergebnisse werden **nicht gespeichert**: jeder Lauf rechnet alles neu (kein `--no-run`).
- **Neuer Ordner je Lauf:** `<output>/<JJJJ-MM-TT_HHMM>/`, darin die Ergebnisse oben und
  `final_eval_config_used.yaml` (Kopie der Settings). Alte Läufe bleiben erhalten.
- **Fehler eines Verfahrens auf einem Bild:** Zelle bleibt leer, Bild und Fehler stehen im Log und
  als Hinweis in der Excel. Die Kennzahlen des Verfahrens werden über die übrigen Bilder gerechnet,
  die Bildzahl `n` steht daneben. Die anderen Verfahren laufen normal weiter.

## Test

Gebaut und geprüft mit synthetischen Daten; der echte Lauf mit den echten Bildern und dem extern
trainierten Modell passiert vor Ort.
