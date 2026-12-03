# Room measurement

Estimate distances in a room from one photo, using [Apple Depth Pro](https://github.com/apple-aiml-research/ml-depth-pro) for metric depth.

Upload a photo, click two points, and get an estimate of the 3D distance between them in metres, centimetres, or feet and inches. Points can sit at different depths, for example from a doorframe to the far wall.

## Setup

Requires [Bun](https://bun.sh), [uv](https://docs.astral.sh/uv/) and about 2 GB of disk for the model checkpoint.

```sh
bun install
bun run setup   # Python 3.12 env in worker/.venv + checkpoints/depth_pro.pt (1.9 GB)
bun run dev     # http://localhost:3000
```

The model takes a few seconds to load at startup; the header shows "Model ready" when it can take photos. Set `PORT` to use another port.

## How it works

```mermaid
sequenceDiagram
    autonumber
    actor U as You
    participant B as Browser<br/>(public/app.ts)
    participant S as Bun server<br/>(server.ts)
    participant W as Python worker<br/>(worker/depth_worker.py)
    participant R as Run folder<br/>(.runs/id/)

    Note over S,W: On startup the server spawns the worker,<br/>which loads Depth Pro once (MPS, CUDA or CPU)
    W-->>S: ready

    U->>B: Drop a room photo
    B->>S: POST /api/depth (multipart upload)
    S->>W: JSON request line on stdin
    Note over W: EXIF-rotate, cap at 1536 px,<br/>run Depth Pro
    W->>R: Write image.jpg and depth.f32
    W-->>S: JSON reply line (size, focal length, timing)
    S-->>B: Run metadata
    B->>S: GET image.jpg and depth.f32
    S-->>B: Files from the run folder

    loop Each measurement (no server call)
        U->>B: Click two points
        Note over B: Back-project to 3D<br/>and measure
    end
```

1. The worker loads Depth Pro once (Apple GPU via MPS, CUDA, or CPU) and handles one request per stdin line.
2. Each photo is EXIF-rotated, capped at 1536 px on the long side (the model's internal resolution), and run through the model. If the EXIF has a 35 mm-equivalent focal length it is used; otherwise the model estimates it.
3. The browser downloads the depth map as raw `float32` metres and does all measuring locally, so clicks are instant.
4. Each clicked pixel `(x, y)` with depth `Z` becomes a 3D point with the pinhole model: `X = (x - W/2)·Z/f`, `Y = (y - H/2)·Z/f`. The length is the straight-line distance between the two points. Depth is the median of a 5×5 window, to avoid single noisy pixels at edges.

The last 20 runs are kept in `.runs/`, which is wiped on restart.

## Accuracy

Results are estimates. They are good enough for "will the sofa fit?" but not for ordering cabinets.

- **Calibrate:** measure something of known size (a standard door, a sheet of A4 paper, a tile), click **Set true length**, and every measurement is rescaled by the same factor.
- **Phone photos help:** EXIF focal length removes one source of error. Screenshots and photos with stripped metadata fall back to the model's estimate.
- **Click on surfaces, not edges:** at an object's silhouette the depth jumps between foreground and background.
- **Mirrors, glass, and glossy floors** report the depth of the reflection.

## Keyboard use

Tab to the photo, move the cursor with the arrow keys (Shift for bigger steps), press Enter or Space to place a point, and Escape to cancel a half-placed measurement.

## Tests

```sh
bun test
```

Covers the depth sampling, back-projection, and unit formatting in `public/geometry.ts`.

## License

Depth Pro's code and weights are under Apple's license (see the upstream repo). This demo only calls the published package.
