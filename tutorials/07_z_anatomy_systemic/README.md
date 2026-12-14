# Extended Z-Anatomy systemic circulation at normal pressure

This case uses the normotensive systemic fit from the dealii-X Virtual Human
campaign. The detailed arterial–venous network has 9,086 anatomical segments,
9,707 cylindrical computational cells and 540 peripheral resistive beds.
MetricFlowX uses DG0 with the HLL-HDG flux, RCR terminals and the signed MOX
aortic inflow. The flow is prescribed continuously over ten 0.8 s heartbeats.

## Systemic circulation replay

[![Preview of the normotensive systemic network colored by pressure](reference/systemic_replay_poster.png)](https://github.com/luca-heltai/metric-flow-x/releases/download/datasets-final-version-v1/z_anatomy_systemic_normal_pressure_replay_v1.mp4)

[Watch the MP4](https://github.com/luca-heltai/metric-flow-x/releases/download/datasets-final-version-v1/z_anatomy_systemic_normal_pressure_replay_v1.mp4). The video replays the archived VTK fields from
0 to 8.0 s at half speed. The network is colored by local pressure, with the
prescribed aortic inflow, volume-weighted mean arterial pressure and cranial
inferior vena cava pressure synchronized to the same simulation time. The
colorbar extension marks values above 160 mmHg.

## Download and run

Download the [normotensive input ZIP](https://github.com/luca-heltai/metric-flow-x/releases/download/datasets-final-version-v1/z_anatomy_systemic_normal_pressure_v1.zip)
and extract it. It contains four ready-to-run files in
`z-anatomy-systemic-normal-pressure/`.

- `network.vtk` contains the vascular grid, vessel properties and terminal RCR coefficients.
- `terminal_connections.csv` contains the calibrated resistances between terminal pairs.
- `inflow.csv` contains the 8,001 signed aortic flow samples in SI units.
- `case.prm` retains the accepted solver settings and selects the downstream probes.

Run from the extracted directory with an existing MetricFlowX executable. The
archived calculation used one MPI rank.

```sh
cd z-anatomy-systemic-normal-pressure
mpirun -np 1 /path/to/blood_flow case.prm
```

In a MetricFlowX checkout with the executable built under `build/`, you can
also download and extract the same ZIP with [download.sh](https://github.com/luca-heltai/metric-flow-x/blob/main/tutorials/07_z_anatomy_systemic/download.sh).
Run these commands from the repository root.

```sh
sh tutorials/07_z_anatomy_systemic/download.sh
cd tutorials/07_z_anatomy_systemic/z-anatomy-systemic-normal-pressure
mpirun -np 1 ../../../build/blood_flow case.prm
```

The run writes `output/zav.pvd` with the native VTK series and
`output/probes.csv` with one row per selected vessel and time, in SI units.
The table gives the vessel IDs and columns used by each organ workflow.

| Organ workflow | Vessel ID | Series |
| --- | ---: | --- |
| Z-Anatomy liver | 94 | `flow_m3_s` at the proper hepatic artery |
| Z-Anatomy liver | 7298 | `pressure_Pa` at the cranial inferior vena cava |
| ExaBrain and cerebral ImmersX–MetricFlowX | 264 | `area_m2` and `flow_m3_s` at proximal left M1 |
| ExaBrain | 269 | `area_m2` at distal left M1 |
| Cerebral ImmersX–MetricFlowX | 5463 | `pressure_Pa` at the left external jugular vein |

Flow signs follow the oriented grid edges. These five vessels are single DG0
cylinders with uniform reference radii. Pressure, area and flow are constant
within each cell in this case, so the midpoint CSV samples the same fields as
the cell endpoints used by Virtual Human. The archived VTK fields verified
this at all 801 output times. The liver workflow adds its own assumed
8 mmHg portal reservoir. The brain workflows use the tenth beat (7.2–8 s)
and apply their own periodic preparation. The pulmonary workflow is supplied
by a separate MOX-driven pulmonary circuit.

### Downstream examples in ImmersX

- [Z-Anatomy liver perfusion](https://luca-heltai.github.io/immersx/tutorials/z-anatomy-liver.html)
  uses hepatic artery flow and inferior vena cava pressure for the Z-Anatomy liver model.
- [Z-Anatomy brain with MRE materials](https://luca-heltai.github.io/immersx/tutorials/z-anatomy-brain-mre.html)
  uses proximal M1 flow and external jugular pressure for the regional model.

## Downstream probes on the final heartbeat

![Six downstream flow, pressure and lumen area traces for the final heartbeat](reference/downstream_last_beat.svg)

The figure uses all 81 samples from 7.2 to 8.0 s in
[`downstream.csv`](https://github.com/luca-heltai/metric-flow-x/blob/main/tutorials/07_z_anatomy_systemic/reference/downstream.csv), with the time axis shifted to
the start of the beat. Flow signs are preserved. Pressure is shown in mmHg,
flow in mL/s and lumen area in mm².

## Archived reference and provenance

[reference/downstream.csv](https://github.com/luca-heltai/metric-flow-x/blob/main/tutorials/07_z_anatomy_systemic/reference/downstream.csv) contains the six series
extracted from the archived result. The accepted run completed at 8.0 s.
Its volume-weighted arterial pressure, averaged over the tenth beat, was
86.095 mmHg against 86.229 mmHg from MOX. The tutorial inputs and probe
locations were checked against the archive without rerunning the transient.

The source deck and calibrated grid are from
`detailed-campaign/systemic/normal_pressure` in the Virtual Human archive.
The inflow comes from `detailed-campaign/inputs/systemic/normal_pressure`.
The organ mapping and archived traces come from
`detailed-campaign/inputs/ports/normal_pressure` and its organ-preparation scripts.
The table gives SHA-256 digests of the archived files.

| Source file | SHA-256 |
| --- | --- |
| `case.prm` | `6b7016b41d124c7647d680fdb6769fdecc261662aab8285996d342a59bbd1a81` |
| `network.vtk` | `fce14dd761aa7d8d2e3e632ffd1276a276ee70e255b7020aa151ff4d038c88a2` |
| `terminal_connections.csv` | `5e5f8df2a62782f7603cf9b7c573ba04d0acb072b4564b4b7c5e02000074c0d9` |
| `inflow.csv` | `5545a8e1204a03bb92014188a77616f235454cbf5e510adecd411987c42b865d` |
| `output/zav.pvd` | `18345fe3ba939e82b03d3633669df1e03579bfd506fc0519bd0128c25faef450` |
| `downstream.csv` | `b0d8b96c20a838ccb347b6b9f7c118a23f981328f4c6d830f7784876a6457834` |

The vascular geometry is a cylindrical centerline adaptation of **Z-Anatomy
— The libre 3D atlas of anatomy — CC BY-SA 4.0**, derived from **BodyParts3D
— The Database Center for Life Science — CC BY-SA 2.1 Japan**. The tutorial
redistributes the Z-Anatomy-derived geometry under CC BY-SA 4.0 in the input VTK.
([Atlas attribution](https://github.com/Z-Anatomy/Models-of-human-anatomy/blob/69a462699601928c00ae2d7a619c65f6a2290571/License.txt) ·
[BodyParts3D](https://dbarchive.biosciencedbc.jp/en/bodyparts3d/download.html) ·
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/))
