# ReFold: a graph database that folds origami

Type an animal. ReFold designs a crease pattern for it on one uncut square, and then a [Relate](https://relatedb.ai) graph folds that paper itself: in Cypher, it places every face, works out which layer lies on which, and poses each limb. Two folds come bundled: a cat on a 24 × 24 square and a gecko on a 40 × 40 square.

[Watch the ReFold demo (1 min 58 sec)](https://www.youtube.com/watch?v=DB3RNA2iFRU)

| [Crease graph · 0:47](https://www.youtube.com/watch?v=DB3RNA2iFRU&t=47s) | [Folded gecko · 1:21](https://www.youtube.com/watch?v=DB3RNA2iFRU&t=81s) |
| --- | --- |
| [![A red graph over the crease lines on the square sheet](docs/media/crease-graph.jpg)](https://www.youtube.com/watch?v=DB3RNA2iFRU&t=47s) | [![The folded gecko with four splayed feet and a long tail](docs/media/gecko-pose.jpg)](https://www.youtube.com/watch?v=DB3RNA2iFRU&t=81s) |

## Origami is graph mathematics

Origami is a field of mathematics and engineering as much as an art, and most of its mathematics is about graphs:
- **A crease pattern is a planar graph.** Its vertices are where creases meet, its edges are creases, and its faces are the paper between them.
- **Each vertex has local laws.** Maekawa's and Kawasaki's theorems say which mountain and valley folds can meet there.
- **Stacking the layers is the hard part.** Whether a whole crease pattern folds flat depends on stacking every layer so that no paper passes through another. Deciding that is NP-hard (Bern and Hayes, 1996).
- **Design starts from another graph.** In Robert Lang's tree method, the animal is a stick-figure tree. Each branch gets its own region of the square, so that distances on the paper are at least the distances along the tree. Lang is also one of the authors of the COrigami paper (see below).

The results fold far more than paper:
- **Space.** Koryo Miura's Miura-ori fold deployed the solar array on Japan's Space Flyer Unit (1995). NASA JPL's starshade is a flower-shaped shield tens of metres across. It was prototyped with origami folds, designed with Lang, so that it fits inside a rocket.
- **Medicine.** Zhong You and Kaori Kuribayashi's origami stent graft (Oxford) is delivered folded and expands inside the blood vessel.
- **Cars.** Lang's flat-folding algorithms were used to simulate how folded airbags inflate.
- **Engineering.** The same mathematics appears in deployable antennas and shelters, foldable robots and mechanical metamaterials.

Every one of these questions is a question about relationships: which face touches which, and which layer must lie above which. That is why ReFold folds inside a graph database.

## Use case

A crease pattern is a drawing of lines. To fold it, you need to know how those lines relate:
- which faces are hinged to which;
- which faces end up on top of each other, and in what order;
- which piece of paper belongs to which leg, ear or tail.

ReFold stores these as a graph you can open and query: faces, hinges, overlaps, layer constraints, and the animal's tree of branches. The paper's state at each step is a set of relationships, and every folding decision is a node you can inspect.

This is for:
- **origami designers**, who can ask *why* a model folds or fails to fold;
- **people learning computational origami**, who can watch every step and read the query behind it;
- **developers**, as an example of a geometric problem solved inside a graph, where Cypher does more than look things up.

## How it uses Relate

- **Mode:** directory. Every fold gets its own new Relate store, for example `out/studio/gecko/gecko.relate/`. That folder is what `relate.connect(path)` creates: nodes, relationships and a write-ahead log.
- **Why this mode:**
  - The graph has to outlive the run. The studio page, the tests and anyone curious reopen it after the fold.
  - One store per fold keeps runs apart: ReFold refuses to reuse an existing store.
  - Relate runs inside the process, with no server. While the shaping model is still working on a live fold, Relate folds the same paper in a background thread.
- **What the graph models:**

```
Prompt -[:GENERATED]-> Run;   Joint -[:BRANCH]-> Branch <-[:ALLOCATES]- Allocation     the animal's tree and its paper
Vertex -[:CREASE]-> Vertex;   Face -[:HINGE {R}]-> Face                                the crease pattern
Piece -[:OWNED_BY]-> Branch,  -[:CUT_FROM]-> Face                                      which paper belongs to which limb
Face -[:OVERLAPS]-> Face;  Face -[:ABOVE]-> Face;  (:Constraint {kind, faces})          derived by Relate: layers
Face.layer                                                                              solved by Relate: stacking order
(:Fold)-[:OF]->Branch, -[:THEN]->(:Fold);  Piece -[:SPLIT_FROM]-> Piece;  Piece.R, t   computed by Relate: the pose
```

| In the graph | Cat | Gecko |
| --- | ---: | ---: |
| `Face` | 100 | 248 |
| `OVERLAPS` | 3,362 | 18,724 |
| `Constraint` | 3,809 | 35,400 |
| `Piece` (after the pose) | 1,022 | 1,244 |
| `Fold` | 24 | 24 |

### What Relate computes

The crease pattern comes in as data. From there Relate does the folding, step by step:

1. **Fold the base** ([queries.py](relate_hybrid/queries.py)). Each face is placed by the product of the crease reflections along its shortest hinge path (`shortestPath` and `reduce`). Every hinge must agree, and the flat-folding laws (Kawasaki and Maekawa) must hold at every vertex.
2. **Find the layers** ([layers.py](relate_hybrid/layers.py)). Cypher finds the faces that overlap (separating-axis test) and the face order at every mountain and valley crease. It then derives the two kinds of stacking constraint that forbid paper from passing through itself: taco-tortilla (Cyrus–Beck clipping) and taco-taco (collinear creases). On a large base these pairwise queries run a few starting faces at a time, to stay within Relate's limit on the size of one value.
3. **Solve the stacking order** ([solver.py](relate_hybrid/solver.py)). Each face carries its above and below relations. A constraint pass and a transitivity pass in Cypher return conflicts and forced orders. Snapshots for backtracking are nodes in the same graph.
4. **Pose the animal** ([pose.py](relate_hybrid/pose.py)). Relate walks the tree from the root and folds each branch's flap about a crease just past its joint, toward the direction the tree asks for. Pieces the crease crosses are cut in Cypher (Sutherland–Hodgman clipping), and the pieces beyond it turn rigidly (Rodrigues' formula). For each branch Relate weighs one slanted fold against a swing followed by a straight tilt, and records its choice as a `Fold` node.

A short Python loop only repeats the solver's passes, runs the batches and walks the branches. The geometry and the decisions are in Cypher.

## Where the crease pattern comes from

For a new prompt, ReFold calls the P57 design engine. A vision-language model describes the animal as a tree with branch lengths and directions. P57 fits the tree onto a square, draws the pleats and assigns mountain and valley folds. Relate takes that signed crease pattern and computes the folded base, layer order and branch pose. With a photo, the model can also request shaping edits from P57. The studio shows the edits the engine accepted.

The cat and gecko include the design engine’s outputs. You can fold both in Relate and play their recorded motion using this folder alone.

### What P57 adds alongside COrigami

We compared P57 with standalone COrigami at `ac6966e` on two development examples. Both engines started from the same branch tree and grid scale and packed the paper from scratch.

- **Less paper for the Junco bird.** P57 fit all eight branches on a 16 × 16 square. Measuring the folded base confirmed all eight requested lengths. COrigami’s configured search found no layout at 16 × 16 and succeeded at 18 × 18. P57’s layout used 21% less paper area (256 versus 324 grid cells).
- **More branches point in the requested direction on the gecko.** On the same 40 × 40 square, P57’s geometric shaper reached 19 of 19 requested directions. COrigami’s default shaper reached 15 of 19. Both preserved all 19 branch lengths. P57’s shaper also reached 19 of 19 on a base built with COrigami’s algorithms.
- **A layer order you can recheck.** Both engines checked that the flat base could be stacked. P57 also saved the order of the faces and checked it again against the exported crease pattern. That gives another program a specific stack to verify.

COrigami finished the timed gecko run faster overall (3.65 seconds versus 32.19 for P57). Both final shaped patterns failed the separate whole-sheet layer check, so the direction counts describe the measured pose.

## Setup and run

### See the bundled folds (no model, no API key)

The share archive includes a ready-to-open `index.html` with both animations. To recompute the graphs yourself, run these commands from the project folder with Python 3.10.

```sh
python3.10 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m relate_hybrid.studio --open
```

This folds every bundled demo in a new Relate store and opens `out/studio/index.html`. It takes about two minutes, most of it the gecko's stacking solve. The page animates the whole pipeline: the tree, the packing, the crease pattern, then Relate's fold, layers, stacking and pose, and last the recorded shaping. A running log beside it names each step with its Cypher query (click one to read it) and its time. `#t=25` in the address opens the page paused at 25 s. Use a new `--out` folder for each run.

### Explore the graph

```python
import relate
db = relate.connect("out/studio/gecko/gecko.relate", read_only=True)

# The fold plan Relate chose, branch by branch
db.execute("""MATCH (f:Fold)-[:OF]->(b:Branch)
              RETURN f.k AS step, b.name AS branch, f.how AS how, f.turn_degrees AS degrees
              ORDER BY step""").fetchall()

# How the stacking constraints break down
db.execute("MATCH (c:Constraint) RETURN c.kind AS kind, count(*) AS n").fetchall()
```

### Run a new prompt

From the project folder, run the setup on macOS or Linux with `uv` installed. It prepares Python 3.10 for Relate and P57 verification, and Python 3.14 for the shaping engine.

```sh
./setup.sh
.venv/bin/python -m relate_hybrid.live
```

Open [the local studio](http://127.0.0.1:8757) and choose a provider under **Run settings → Provider**. A text prompt supplies the animal’s branch tree. For photo-guided shaping, a vision-language model (VLM) compares the reference photo with views of the folded paper and proposes edits for P57 to check.

| Provider | Model for photo-guided shaping |
| --- | --- |
| Nebius | `zai-org/GLM-5.4` is ReFold’s default and was used for the photo-guided kangaroo demo. |
| OpenAI | Choose **OpenAI** and enter `gpt-6.2-sol` or `gpt-6.2-astra` as the model ID. ReFold omits `temperature` automatically for both. Both models returned a pose description in a live test with the kangaroo reference image. A full fold with these models is still unverified. [OpenAI models](https://developers.openai.com/api/docs/models) · [Request requirements](https://developers.openai.com/api/docs/guides/latest-model) |
| OpenRouter | Choose a chat model with image input, text output, and JSON response support. Enter its full OpenRouter model ID. [Browse image-input models](https://openrouter.ai/models?input_modalities=image&output_modalities=text) |

Enter the provider’s API key in **Run settings** or configure it in `.env`. The generator, shaping tools and fold animation solver are bundled under `engine/`.

Type an animal, optionally add a photo, and watch it fold. With a photo, the VLM may also bend a branch partway along it, as on the gecko's spine; the server turns that tool on for its runs. Each stage streams to the page as soon as it is computed. As soon as the signed crease pattern exists, Relate folds it in a new graph while the VLM keeps shaping. A failure stops the page at that stage, with the reason. The server folds the bundled demos first, so it takes about two minutes to start.

You can also configure the provider through environment variables or a local `.env` in the project folder.

| Setting | `.env` variables |
| --- | --- |
| provider | `SHAPER_VLM_PROVIDER` = `nebius` (the default), `openrouter` or `openai` |
| API token | `NEBIUS_API_KEY`, `OPENROUTER_API_KEY`, `OPENAI_API_KEY` |
| model | `SHAPER_VLM_MODEL`, or the provider's own `NEBIUS_MODEL`, `OPENROUTER_MODEL`, `OPENAI_MODEL`; the default is `zai-org/GLM-5.4` on Nebius Token Factory |
| endpoint | `NEBIUS_BASE_URL`, `OPENROUTER_BASE_URL`, `OPENAI_BASE_URL` (optional) |

The page’s **Run settings** override the configured provider, model and token for runs started from that page. Your API token stays in the browser tab and goes only to this local server. The server passes it to the run and never writes it to disk.

Photo runs use P57's opt-in `--photo-first-pose`. After the tree and signed base
are frozen, one photo assessment selects every named branch heading and the body's
incline relative to up. Deterministic positioning runs on that original paper;
independent saved-mesh measurements must attain all selected headings before that
start is labelled positioned. A failed whole-set attempt returns to the verified
base, retaining the body's rigid global posture, and gives the ordinary posing
loop its rejected targets. The VLM still judges the paper and explicitly finishes
posing before detail shaping. A first model failure preserves the checked base
and reports failure. The saved global posture persists through later tools and
exports; it is a rigid placement, not an internal fold or a physical motion proof.

For a supplied tree, add `--photo-first-pose --shaper-reference-image PHOTO` to
`engine/scripts/run_native_generator.py` with the ordinary tree/grid/shape/output options.
This selects photo-guided VLM shaping automatically. `--position-from-tree` keeps
its old meaning and cannot be combined with `--photo-first-pose`; ordinary CLI
defaults are unchanged. Targets and their complete mesh readback are saved as
`vlm/photo_pose_targets.json` and `vlm/photo_position_readback.json`. A failed
construction retains its diagnostic report under `vlm/photo-position/`.

A live fold takes minutes, longer with a photo, and the packer may not find a layout for every tree. The server listens on 127.0.0.1 only and folds one animal at a time. Each run keeps its files under `out/serve/<server start>/live/<run>/`, with the store at `relate/fold.relate`. To try the live path without calling a model, `--replay RUN TREE_GENERATION` (absolute paths) replays a saved run while Relate folds it live.

In **Run settings → Paper size**, **Auto · 24 × 24 → 32 × 32** starts at 24 × 24 and enables the generator's one bounded retry at 32 × 32 after a packing no-layout or work-limit result. The tree and its requested branch lengths stay fixed. Choose **Fixed · 24 × 24** or **Fixed · 32 × 32** to disable the retry. API requests omit `grid` for Auto; an explicit `grid`, including `24`, fixes the square. `request.json` records the original `requested_square_grid`, the current `square_grid` and `packing_attempts`; the first failed base is retained separately. Relate ingests the effective square, and the studio updates its paper size and retains the retry history even when the retry's progress event passed between polls. Saved demos and replay keep their recorded square.

### Tests

```sh
.venv/bin/python -m unittest tests.test_cat tests.test_controls
```

- `test_cat` runs all four Relate steps on the cat. It checks that the fold, layers and stacking match P57's independent results, and that every branch reaches its direction with no tears in the paper.
- `test_controls` breaks copies of the graph on purpose and checks that the right test catches each break:
  - an unfolded crease;
  - a flipped mountain;
  - two swapped layers;
  - a shifted piece.

## Where the data lives

- **Bundled inputs.** The [cat](demo/cat) includes the tree generated from the prompt “cat”. The [gecko](demo/gecko) uses a supplied 19-branch tree. Each folder includes the signed crease pattern, paper ownership, verification data and animation frames.
- **Animation.** Playback uses the included `motion/act1.json` for each animal. To regenerate frames, use a Python environment with NumPy, SciPy and the Act I solver’s dependencies. The pinned COrigami solver is included under `engine/vendor/origami-design`. After building the studio, run the following command for the desired demo.

  ```sh
  .venv/bin/python motion/act1.py demo/cat --layers out/studio/cat/data.json
  ```
- **Stores you build:** `out/studio/<name>/<name>.relate/`, next to the page's `data.json`, `report.json` and crease-pattern SVG.

## Results

| Step | Cat, 24 × 24 | Gecko, 40 × 40 | Compared with P57 |
| --- | --- | --- | --- |
| 1 · Fold | 100 faces; 171/171 hinges agree; Kawasaki and Maekawa 72/72 | 248 faces; 1,007/1,007 hinges agree; Kawasaki and Maekawa 214/214 | same fold, zero difference from P57's exact readback |
| 2 · Layers | 3,362 overlapping pairs, 171 crease orders, 2,274 taco-tortilla, 1,535 taco-taco | 18,724 overlapping pairs, 1,007 crease orders, 11,920 taco-tortilla, 10,616 taco-taco | identical sets |
| 3 · Order | 3,980/3,980 constraints met; 25 passes, 0 backtracks, 4.6 s | 36,407/36,407 constraints met; 35 passes, 0 backtracks, 91 s | P57's checker accepts both (0 errors); each a different valid stacking from P57's |
| 4 · Pose | 24 folds in 0.6 s; 15/15 branches on target; 576 squares; 0 tears at 682 shared points | 24 folds in 1.0 s; 19/19 branches on target; 1,600 squares; 0 tears at 1,265 shared points | cat: same fold plan on 14 of 15 branches |

On the cat, the base queries take under 10 ms each, and the layer derivation about 0.8 s. On the gecko, the layer derivation takes about 21 s, and the stacking solve dominates at 91 s. The gecko's taco-taco query creates 23,480 constraint nodes, which are 10,616 distinct constraints; the repeats are all met too. This shows that the folding can run in a graph. It makes no claim that Relate is faster or more correct than P57's own Python.



## Credits

- **COrigami.** Tom Zahavy et al., *COrigami: An AI Pipeline for Co-Designing Flat-Foldable Visually Recognisable Origami*, 2026, [arXiv:2606.26299](https://arxiv.org/abs/2606.26299)  [Code](https://github.com/google-deepmind/origami-design).
- P57 implements the paper's pipeline with its own packer and contour pleater. Its straight-strip signer, the 21 shaping tools, the folded-mesh construction and the FOLD codecs are adapted from this repository at commit `ac6966e`. See the [third-party notices](THIRD_PARTY_NOTICES.md) for license details.
- **Fold animation:** COrigami's Act I solver, [`scripts/optimize_act1_lm.py`](https://github.com/google-deepmind/origami-design/blob/ac6966e0628fec5a627ac6da1d67b655ff167d54/scripts/optimize_act1_lm.py) at `ac6966e` (Apache-2.0), run unmodified offline by [`motion/act1.py`](motion/act1.py). The page decodes and plays its frames from the flat sheet to Relate's folded base.
- **Flat-Folder** by Jason S. Ku ([origamimagiro/flat-folder](https://github.com/origamimagiro/flat-folder), MIT), ported to Python for P57's layer proof.
- **Box Pleating Studio** by Mu-Tsun Tsai ([bp-studio/box-pleating-studio](https://github.com/bp-studio/box-pleating-studio), MIT), whose regular-region rules P57's pleater adapts.
- **[Relate](https://github.com/relatedb/relate)** by Neo4j: the graph that does the folding.

## Disclosures

- **Trademarks.** Relate and Neo4j are trademarks of Neo4j, Inc. ReFold is an independent project. It is not affiliated with, sponsored by or endorsed by Neo4j. This repository uses the Relate name only to identify the product, and does not use the Relate logo or mascot.
- **AI use.** The live pipeline can call a model through OpenAI, OpenRouter or Nebius Token Factory. The selected model writes the animal's tree and, with a photo, chooses among P57's checked shaping tools. It never draws a crease. AI coding agents (Claude Code and Sol 6.1 agents) wrote and reviewed much of the code and documentation under the author's direction. The author set the research direction and checked the results.
