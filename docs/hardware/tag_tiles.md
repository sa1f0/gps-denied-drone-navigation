# 3D-printed tag tiles

Nine flat tiles that calibrate the camera and mark the 8 m path. The files are in `output/documents/tag_tiles_20261229/`.

## Print

Each tile is 125 × 125 × 2.4 mm, about 35 cm³ of plastic when solid (roughly 45 g). **Six are enough to calibrate; nine cover the 8 m path at 1 m spacing.** Print one first and check it.

| Printer | Files | Colours |
|---|---|---|
| One nozzle | `one_nozzle/tile_N.stl` | Start with white. **Change to black at 2.0 mm** (the last two 0.2 mm layers) |
| Two colours (AMS or similar) | `two_colour/tile_N_white.stl` and `tile_N_black.stl` | Load both as parts of one object. The top comes out flat |

- Use **matte** filament. Shiny plastic reflects lamps and hides the tag.
- 0.2 mm layers, 100% scale, tag facing up. Turn ironing off.
- Let the bed cool before you remove a tile. Reprint any tile that rocks by more than about 0.5 mm on a flat table.
- Measure the black square with calipers. It should be 100 mm. Use your number in the command below.

For a smaller bed, `--tag-mm 80` makes 100 mm tiles:

```powershell
& "$HOME\venvs\x500_station\Scripts\python.exe" tools/camera/make_tag_tiles.py --tag-mm 80
```

## Calibrate the camera

1. Scatter 6 to 9 tiles, face up, over about 1.2 × 0.8 m of floor. Use bright light. Exact positions don't matter, but **don't move them once you start**.
2. In X500 Station, open **Camera**, use 1280 × 720, and set focus for flying height (**0.67** for 1.5 m). Leave it locked.
3. Tick **Record** and press **Start tracking**.
4. Hold the camera 1 to 1.5 m from the tiles. Visit about 30 views and **hold still for a second at each**. Tilt 20 to 40 degrees in most of them, in all directions, and turn the camera too. Get tiles into every corner of the picture.
5. Press **Stop tracking**, then copy the recording from **Logs** to this PC.
6. Run this with your folder and caliper measurement:

```powershell
& "$HOME\venvs\x500_station\Scripts\python.exe" tools/camera/calibrate_from_tiles.py "C:\path\to\recording" --tag-mm 100
```

A folder of ordinary photos from the same camera, focus and picture size also works.

It prints **GOOD** or says what to improve. It also predicts the distance between two tile centres: **measure that with a tape before you pick the tiles up**. A difference above 1% means the tag size is wrong or a tile moved.

### Put the result on the Pi

Replace the folder name with the one the tool printed.

```powershell
ssh -i "$HOME\.ssh\x500_pi" pi@raspberrypi.local "mkdir -p geolocalization-dev/calibration"
```

```powershell
scp -i "$HOME\.ssh\x500_pi" "output\calibration_XXXX\camera.json" pi@raspberrypi.local:geolocalization-dev/calibration/camera.json
```

This replaces any calibration already there. Then tick **Setup → Use the calibration file on the Pi**. The calibration only fits the same picture size and focus.

## Mark the 8 m path

`layout.json` expects tile 0 at 0 m, tile 1 at 1 m and so on, with even numbers 0.25 m left of the tape and odd numbers 0.25 m right.

- The **wide black mark points forward**. The thin marks on the other edges line up with a tape or string.
- With 1 m spacing at 1.5 m height, one tile is usually in view, with a gap of about 4 cm midway between tiles. At 1.2 m the gap grows to about 25 cm. Position isn't scored in the gaps. For no gaps, print 17 tiles: `tools/camera/make_tag_tiles.py --count 17 --spacing-m 0.5`.
- Edit `layout.json` if you place a tile somewhere else, or if your tag isn't 100 mm (`tag_m`).
- `tools/flow/flow_bench.py RECORDING --layout output/documents/tag_tiles_20261229/layout.json --calibration CAMERA.json` scores the run. Tiles are hidden from the position estimate.

## Tested so far

Only on rendered photos with a known camera: 20 photos, 9 tiles tilted by about 0.3 mm, lens distortion, blur, noise and the raised black edges.

| Photos | Lens error in measured distance (3 runs) | Tape check error |
|---|---|---|
| Tilted, sharp | 0.04% at most | 0.12% |
| Tilted, blurry and noisy | 0.10% at most | 0.11% |
| Nearly level | up to 0.67% | 0.06% |

No tile has been printed or photographed yet. Real lamps, shiny filament and a rolling shutter may make it worse.

## Files

`localnav/tag_tiles.py` (tiles and solver), `tools/camera/make_tag_tiles.py`, `tools/camera/calibrate_from_tiles.py`, `tests/test_tag_tiles.py`. They need only NumPy and OpenCV.
