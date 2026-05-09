# Reflective Color Sensor

This is the final EECS 111A reflective optical color-sensing program. It uses a
Tkinter GUI, Digilent Analog Discovery digital outputs, and the LF356 circuit
output voltage to train and recognize red, blue, and idle states.

## Hardware Setup

- Red LED control: `DIO0`, NPN low-side driver, `HIGH = ON`, `LOW = OFF`
- Blue LED control: `DIO1`, NPN low-side driver, `HIGH = ON`, `LOW = OFF`
- Sensor signal: LF356 `VOUT` connected to Analog Discovery scope `CH1`
- Ground: the external circuit and Analog Discovery must share ground

## Run

Run the GUI from the project folder:

```powershell
cd reflective_color_sensor
python main.py
```

## Measurement Method

The program automatically scans the sensor in this order:

```text
OFF -> RED -> BLUE
```

For each scan, it records the LF356 output voltage with both LEDs off, then with
the red LED on, then with the blue LED on. The useful reflected-light signals
are computed by subtracting the OFF baseline:

```text
R = |red - off|
B = |blue - off|
```

The response is then normalized into a two-value color vector:

```text
[R / (R + B), B / (R + B)]
```

This normalization helps reduce sensitivity to target distance and overall
brightness changes.

## GUI Functions

- `Training Mode`: collect calibration data for `idle`, `red`, and `blue`.
- `Recognition Mode`: classify the live sensor vector using saved training data.
- `Data name`: custom name for a training run.
- `Samples`: number of samples to collect for one training run, from `20` to `100000`.
- `Train Idle`, `Train Red`, `Train Blue`: collect and save labeled training data.
- `Clear Live Model`: clear the currently active in-memory model without deleting saved data.
- `Saved Training Data`: shows all saved training runs.
- `Use Selected`: use only the selected saved runs for prediction.
- `Use All`: use all saved runs for prediction.
- `Rename`: rename a selected saved run.
- `Delete`: delete selected saved runs from the saved data file.
- `Reload`: reload saved training data from disk.
- `Open Folder`: open the saved data folder.

Saved runs marked with `*` are currently active for prediction. The `Active
prediction data` line in the main panel also lists which saved runs are being
used by the classifier.

## Recognition Algorithm

The classifier uses k-nearest-neighbor matching with `K = 5`. During recognition,
the live `[R, B]` vector is compared with the active saved training samples. The
program averages the distances to the closest saved samples for each label and
predicts the closest label.

If the closest match is too far away, the output becomes `UNCERTAIN`. The
confidence and model distance shown in the GUI indicate how close the current
measurement is to the active saved data.

## File Structure

```text
reflective_color_sensor/
    main.py
    README.md
    color_sensor/
        __init__.py
        hardware.py
    saved_training_data/
        training_sessions.json
```

## Code Structure

`main.py` is the main application. It creates the Tkinter interface, runs the
automatic scan loop, displays raw and processed voltages, handles training and
recognition modes, manages saved data, and performs k-nearest-neighbor
classification.

`color_sensor/hardware.py` is the hardware-control layer. It opens the Digilent
Analog Discovery, enables DIO0 and DIO1, controls the red and blue LEDs, records
LF356 `VOUT` from scope CH1, and imports the local `WF_SDK` package from the
repository's `lab10` folder.

`color_sensor/__init__.py` marks `color_sensor` as a Python package so that
`main.py` can import `DigilentController` from `color_sensor.hardware`.

`saved_training_data/training_sessions.json` stores the saved calibration data.
Each saved run contains its name, label, sample count, center vector, and sample
vectors. This file is automatically loaded when the GUI starts.

