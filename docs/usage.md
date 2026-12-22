# Bedienung – alle Skripte auf einen Blick

Alle Befehle im Projektordner, mit der Python der `.venv`:

```powershell
cd E:\Arbeit\Pore_Detection
.venv\Scripts\python <skript> [optionen]
```

## Installation (einmalig)

```powershell
.venv\Scripts\python -m pip install -r requirements.txt
# optional, GPU-Wege + U-Net:
.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cu126
.venv\Scripts\python -m pip install "segmentation-models-pytorch>=0.5"
```

## Übersicht

| Was | Befehl | Einstellungen | Ergebnis |
|---|---|---|---|
| Porenerkennung (Kommandozeile) | `main.py` | Config im Hauptordner | `output/<ID>_results/` |
| Porenerkennung (GUI) | `gui_main.py` | Config im Hauptordner, Pfade im Launcher | wie oben, danach Viewer |
| Einstellungen von Hand finden | `tools/find_settings.py [bild]` | Config im Hauptordner | beste Parameter im Terminal |
| Finale Evaluation aller Verfahren gegen Masken | `dataset_eval/final_eval.py` | `dataset_eval/final_eval_config.yaml` | `test/evaluation/<datum>_<zeit>/` |
| Synthetische Testbilder erzeugen | `syntetic_test/generate.py` | `syntetic_test/synth_config.yaml` | `syntetic_test/output/` |
| Pipeline auf synthetischen Bildern prüfen | `syntetic_test/evaluate.py` | Config im Hauptordner | Werte im Terminal |

## Viele IDs auf einmal (Überordner)

Nur im Launcher: Haken **„Folder mode“** setzen (beim Start immer aus, steht
nicht in der Config) und das Eingabefeld auf einen Überordner zeigen lassen, in dem die ID-Ordner
liegen. Die Kommandozeile (`main.py`) liest immer genau einen ID-Ordner ein.

```
<Überordner>/
  193193/   img01.tif, img02.tif, ...
  193194/   ...
```

Jeder Unterordner wird nacheinander als eigener Lauf gerechnet, die Ergebnisse liegen wie bei einem
einzelnen Lauf in `<output.dir>/<ID>_results/`. Ordner ohne Bilder, `output.dir` selbst und
`*_results`-Ordner werden übersprungen. Bestehende Ergebnisse einer ID werden überschrieben.
Scheitert eine ID, steht das im Log und es geht mit der nächsten weiter; „Cancel“ hört nach dem
aktuellen Bild auf, die restlichen IDs bleiben unangetastet. Die Eingaben pro Bild (Reiter
„Evaluations“) sind dann ausgeblendet, alle Bilder bekommen die Werte der Config. Nach dem Lauf
öffnet der Viewer (Haken „Open viewer“ bzw. gleichnamiger Knopf) die `<ID>_results`
aller IDs dieses Laufs. Später mit **„Open results…“** den Ausgabeordner wählen: Der Viewer öffnet alle
`<ID>_results`-Ordner darin (Reihenfolge wie beim Lauf) und blättert mit ‹ › durch die Bilder aller
IDs hintereinander, auch über ID-Grenzen hinweg vorgeladen. Im Kopf steht die ID des gezeigten
Bildes; Errors, ID values, Settings und Korrekturen gehören immer zu dieser ID (Korrekturen landen
in deren `<ID>_results`). Wird statt des Ausgabeordners ein einzelner `<ID>_results`-Ordner gewählt,
öffnet nur dieser. Ohne den Haken erwartet der Knopf wie bisher einen `<ID>_results`-Ordner.
Der Knopf öffnet auch Ergebnisse früherer Läufe.

Jedes Skript zeigt mit `--help` seine Optionen. Häufige:

- `final_eval.py --config andere.yaml`: andere Einstellungsdatei

## Verfahren wechseln

Das Programm nimmt die **eine** `config*.yaml` im Hauptordner. Zum Wechseln die aktuelle nach
`configs/` zurückschieben und die gewünschte von dort in den Hauptordner ziehen, z. B.
`configs/config.yaml` (Standard) oder `configs/config_unet.yaml`. Keine oder mehr als eine
`config*.yaml` im Hauptordner = Fehler mit den gefundenen Namen. Der Launcher zeigt den Namen der aktiven
Config im Log (ihren Inhalt im Reiter „Config“), `main.py` im Terminal.

Jede Variante ist eine vollständige Pipeline, in der nur Vorverarbeitung, Detektion und
Porenschritte geändert sind. Zum Vergleichen die finale Evaluation laufen lassen (unten).

## Einbettmittel anpassen

Im Viewer oben auf `imagej ▾` klicken und den Regler ziehen: links = mehr Probe, rechts = mehr
Einbettmittel. Das Einbettmittel ändert sich live, erst „OK“ rechnet das Bild neu. Für alle Bilder:
`threshold_offset` unter `sample.roi` in der Config setzen. Der Eintrag muss dort stehen (0 = wie ImageJ).

## U-Net einsetzen

Das U-Net wird außerhalb dieses Projekts trainiert. Ein Modell ist ein Ordner mit `weights.pt` und
`model.yaml` (Encoder, Normierung, Patchgröße, Überlappung, Schwelle).

1. Den Modellordner nach `models/<name>/` legen.
2. In `config_unet.yaml` den Wert `model_dir: models/<name>` eintragen und die Datei als einzige
   Config in den Hauptordner legen. Für die Evaluation zusätzlich eine Config mit diesem
   `model_dir` in den Methodenordner (z. B. `configs/hellfeld/`) legen.

**Wichtig:** Das Modell gilt für die Vergrößerung bzw. das Objektiv der Trainingsbilder, denn es wird
nicht skaliert.

## Finale Evaluation

Bewertet alle Verfahren auf zurückgehaltenen Testbildern mit Masken, um sich für das beste zu
entscheiden. Alle Entscheidungen dazu: `docs/plan_final_evaluation.md`.

```
test/
  images/  intern/  extern/  ...     jeder Unterordner = eine Gruppe
  masks/   intern/  extern/  ...     gleicher Dateiname (Endung darf abweichen), weiß = Pore
```

```powershell
.venv\Scripts\python dataset_eval/final_eval.py
```

- Verfahren = jede `config*.yaml` im Ordner `methods` der Settings (Standard `configs/hellfeld/`),
  Spaltenname = Dateiname ohne `config_`.
- Jedes Verfahren läuft durch die echte Pipeline (mit Kacheln). Immer aus: Probenstufe,
  `mask_steps`, alle `label_steps` außer `keep_label_steps` (und `pore_properties`). Gezählt wird
  mit Connectivity 8. Das U-Net läuft ohne Preprocessing.
- Jeder Lauf schreibt einen neuen Ordner `test/evaluation/<datum>_<zeit>/`:
  `porosity.xlsx`, `pixel_f1.xlsx`, `recall_precision_size.xlsx` (je ein Sheet pro Gruppe und
  `merged`, native Excel-Diagramme, Sheet `notes` mit Fehlern und Entferntem) und
  `area_error/<gruppe>/<verfahren>.png`.
- Scheitert ein Verfahren an einem Bild, bleibt die Zelle leer; die anderen laufen weiter.
