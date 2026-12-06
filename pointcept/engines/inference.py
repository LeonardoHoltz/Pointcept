"""
Interactive inference for point clouds.

`tools/test.py` walks a dataset on disk and writes predictions out. This does
the opposite: the model is built once and kept resident, and scenes arrive one
at a time over HTTP from the viewer, which wants an answer back while a user
waits.

A scene arriving on the wire is turned into the same `data_dict` a Dataset would
hand to a DataLoader, and run through the config's own `data.test.transform` and
`test_cfg.post_transform`.

Deliberately *not* included are the two averaging steps `tools/test.py` performs:

  * `test_cfg.voxelize` in "test" mode, which splits a scene into fragments that
    each carry one point per voxel (repeating points to pad sparse cells), and
  * `test_cfg.aug_transform`, which re-runs the scene under several rotations.

`SemSegTester` sums a softmax over all of those and reports the vote. That is the
right thing for a benchmark number and the wrong thing for inspecting a model:
what comes back is a mean over a dozen forward passes, not something the network
ever produced. Here a scene is one forward pass and the reply carries the raw
logits, so what the viewer colours by is the network's actual output.

The cost of dropping voxelization is that every input point is kept, with no
per-voxel deduplication. Backbones that serialize or attend over `grid_coord`
(PTv3, and anything Point-based) are fine with that. A backbone that builds a
`spconv.SparseConvTensor` expects unique voxel indices, so if you serve one of
those and see nonsense, that is the reason.

Three request kinds are served:

  predict           per-point class probabilities for the whole scene
  ceteris_paribus   one object moved through a range of offsets, the model
                    re-run at each, reporting the object's own probabilities
  saliency          which points the model leaned on when classifying an object

Author: written for the pc-seg-interpretability viewer.
"""

import contextlib
import copy
from collections import OrderedDict

import numpy as np
import torch

from pointcept.datasets.transform import Compose
from pointcept.datasets.utils import collate_fn
from pointcept.models.builder import build_model
from pointcept.utils.logger import get_root_logger


# --------------------------------------------------------------------------
# turning a wire payload into the data_dict a DataLoader would produce
# --------------------------------------------------------------------------

def arrays_to_data_dict(arrays, name="scene"):
    """
    The viewer's arrays, as the assets a Dataset would have loaded off disk.

    `xyz` and `rgb` arrive as [3, N] because three contiguous per-axis arrays
    laid end to end already *are* a C-contiguous [3, N] -- nothing was
    interleaved on the way out, so nothing is de-interleaved here beyond one
    transpose to the [N, 3] the transforms expect.
    """
    if "xyz" not in arrays:
        raise ValueError("the payload carries no `xyz` array")

    xyz = np.asarray(arrays["xyz"], dtype=np.float32)
    if xyz.ndim != 2 or xyz.shape[0] != 3:
        raise ValueError(f"`xyz` must be [3, N], got {list(xyz.shape)}")
    num_points = xyz.shape[1]

    data_dict = {
        "name": name,
        "split": "test",
        "coord": np.ascontiguousarray(xyz.T, dtype=np.float32),
    }

    # Colour. Datasets carry it as 0..255 floats and let NormalizeColor scale it,
    # so hand it over in that range rather than pre-normalising here.
    if "rgb" in arrays:
        rgb = np.asarray(arrays["rgb"])
        if rgb.shape != (3, num_points):
            raise ValueError(f"`rgb` must be [3, {num_points}], got {list(rgb.shape)}")
        data_dict["color"] = np.ascontiguousarray(rgb.T, dtype=np.float32)
    else:
        # A model trained with colour still needs the channels; mid-grey is the
        # least-committal filler and matches what NormalizeColor maps to ~0.
        data_dict["color"] = np.full((num_points, 3), 127.5, dtype=np.float32)

    # Normals arrive as three separate scalar fields, one per axis, because the
    # viewer flattens every non-colour attribute to [N].
    normal = _stack_axes(arrays, "normal", num_points)
    if normal is not None:
        data_dict["normal"] = normal

    # The model does not read these at test time, but the pipeline pops them.
    data_dict["segment"] = _first_field(
        arrays, ("segment", "segment20", "label", "classification"), num_points
    )
    data_dict["instance"] = _first_field(arrays, ("instance", "object_id"), num_points)
    return data_dict


def _stack_axes(arrays, stem, num_points):
    """Rebuilds an [N, 3] asset from `<stem>_x|_y|_z` scalar fields."""
    keys = [f"{stem}_{a}" for a in ("x", "y", "z")]
    if not all(k in arrays for k in keys):
        return None
    cols = [np.asarray(arrays[k], dtype=np.float32).reshape(-1) for k in keys]
    if any(c.shape[0] != num_points for c in cols):
        return None
    return np.ascontiguousarray(np.stack(cols, axis=1), dtype=np.float32)


def _first_field(arrays, names, num_points):
    for n in names:
        if n in arrays:
            col = np.asarray(arrays[n]).reshape(-1)
            if col.shape[0] == num_points:
                return col.astype(np.int32)
    return np.full(num_points, -1, dtype=np.int32)


# --------------------------------------------------------------------------
# the engine
# --------------------------------------------------------------------------

class InferenceEngine:
    """
    A resident model plus the config's own test-time pipeline.

    Built once at startup so that a request costs a forward pass and nothing
    else -- no weight loading, no dataset scan.
    """

    def __init__(self, cfg, weight=None, device=None, grid_size=None, verbose=True):
        self.cfg = cfg
        self.logger = get_root_logger()
        self.device = torch.device(
            device if device is not None
            else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.num_classes = int(cfg.data.num_classes)

        test_cfg = cfg.data.test
        self.transform = Compose(test_cfg.get("transform", []))
        self.post_transform = Compose(test_cfg.test_cfg.get("post_transform", []))

        # `grid_coord` is normally a by-product of GridSample. Without it the
        # value is computed with GridSample's own arithmetic (see `prepare`), so
        # the lattice matches the one used in validation. The config's voxelize
        # block is read for this number only, never run.
        voxelize = test_cfg.test_cfg.get("voxelize", None)
        self.grid_size = (
            grid_size if grid_size is not None
            else (voxelize.get("grid_size") if voxelize is not None else None)
        )

        self.model = self._build_model(weight, verbose=verbose)

    # -- setup -------------------------------------------------------------

    def _build_model(self, weight, verbose=True):
        model = build_model(self.cfg.model)
        if verbose:
            n = sum(p.numel() for p in model.parameters() if p.requires_grad)
            self.logger.info(f"Num params: {n}")
        if weight:
            checkpoint = torch.load(weight, map_location="cpu", weights_only=False)
            state = checkpoint.get("state_dict", checkpoint)
            cleaned = OrderedDict(
                # Checkpoints from a DDP run carry a "module." prefix; serving is
                # single-process, so strip it.
                (k[7:] if k.startswith("module.") else k, v) for k, v in state.items()
            )
            model.load_state_dict(cleaned, strict=True)
            if verbose:
                self.logger.info(
                    f"=> Loaded weight '{weight}' (epoch {checkpoint.get('epoch', '?')})"
                )
        elif verbose:
            self.logger.warning("=> No weight given; the model is randomly initialised.")
        return model.to(self.device).eval()

    @staticmethod
    def _mask_in_canonical(sel, canonical, meta):
        """
        Carries a scene-length boolean mask onto the canonicalised points.

        Most test pipelines only translate, so the two line up one-to-one. A
        pipeline that resamples at scene level leaves an `inverse` behind; a
        canonical point is then part of the object if any original point that
        maps to it is.
        """
        n_canonical = canonical["coord"].shape[0]
        if sel.shape[0] == n_canonical:
            return sel
        if "inverse" not in meta:
            raise ValueError(
                f"the pipeline resampled {sel.shape[0]} points to {n_canonical} "
                "without an `inverse`, so the object cannot be located"
            )
        out = np.zeros(n_canonical, dtype=bool)
        out[np.asarray(meta["inverse"])[sel]] = True
        return out

    # -- pipeline ----------------------------------------------------------

    def canonicalize(self, data_dict):
        """
        The scene-level half: the config's `transform`, which is what puts a
        scene in the frame the model was trained in.

        Kept separate from `prepare` below so that a sweep can canonicalise once
        and then move an object inside a *fixed* frame. Running it per step
        instead would let a transform like CenterShift re-centre the whole scene
        as the object moves, which is precisely the confound a ceteris paribus
        sweep exists to avoid.
        """
        data_dict = self.transform(copy.deepcopy(data_dict))
        meta = {"segment": data_dict.pop("segment"), "name": data_dict.pop("name")}
        if "origin_segment" in data_dict:
            assert "inverse" in data_dict
            meta["origin_segment"] = data_dict.pop("origin_segment")
            meta["inverse"] = data_dict.pop("inverse")
        return data_dict, meta

    def prepare(self, canonical):
        """
        The config's `post_transform`, then collation -- one input dict holding
        every point of the scene, ready for a single forward pass.
        """
        data = copy.deepcopy(canonical)
        # Without GridSample there is nothing to map back from, so the identity
        # is the honest `index`. Collect asks for it by name.
        data["index"] = np.arange(data["coord"].shape[0])
        if "grid_coord" not in data:
            if self.grid_size is None:
                raise ValueError(
                    "the pipeline needs a grid size to derive `grid_coord`; the "
                    "config has no test_cfg.voxelize.grid_size, so pass one "
                    "explicitly with --grid-size"
                )
            # Exactly GridSample's arithmetic: floor onto a lattice anchored at
            # the origin, then rebase on the lowest occupied cell. Point.sparsify()
            # has a fallback that instead anchors on the cloud's own minimum
            # corner, which is a sub-voxel phase shift of the same lattice -- on a
            # ScanNet scene it puts only ~4% of points in the cell validation used.
            # Matching GridSample keeps the grid the model sees identical to the
            # one it was validated on.
            # float64 deliberately: GridSample divides by a 0-d numpy array, which
            # promotes, whereas dividing float32 coords by a plain Python float
            # stays in float32 and lands the odd boundary point in the wrong cell.
            coord = np.asarray(data["coord"], dtype=np.float64)
            grid_coord = np.floor(coord / self.grid_size).astype(np.int64)
            data["grid_coord"] = (grid_coord - grid_coord.min(axis=0)).astype(np.int32)

        input_dict = collate_fn([self.post_transform(data)])
        for k, v in input_dict.items():
            if isinstance(v, torch.Tensor):
                input_dict[k] = v.to(self.device, non_blocking=True)
        return input_dict

    # -- predict -----------------------------------------------------------

    @torch.inference_mode()
    def predict(self, data_dict):
        """Raw per-point logits for the whole scene, [N, K]. One forward pass."""
        canonical, meta = self.canonicalize(data_dict)
        return self._predict_canonical(canonical, meta)

    @torch.inference_mode()
    def _predict_canonical(self, canonical, meta):
        """`predict` for a scene already through `canonicalize`."""
        logits = self.model(self.prepare(canonical))["seg_logits"]
        out = logits.float().cpu().numpy()
        if "inverse" in meta:
            out = out[np.asarray(meta["inverse"])]
        return out

    # -- ceteris paribus ---------------------------------------------------

    @staticmethod
    def _rotation(axis, angle):
        """Rodrigues: the 3x3 matrix turning `angle` radians about unit `axis`."""
        x, y, z = np.asarray(axis, dtype=np.float64) / np.linalg.norm(axis)
        k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
        return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * (k @ k)

    @torch.inference_mode()
    def ceteris_paribus(self, data_dict, mask, direction, offsets, on_progress=None,
                        rotation_axis=None):
        """
        Holds the scene still, slides one object along `direction`, and reports
        the object's own raw logits at each stop -- [S, K, M].

        The rest of the scene is genuinely untouched: only the masked
        coordinates move between positions, so a change in the curve can only
        come from where the object sits.

        With `rotation_axis`, `offsets` are angles in radians instead, and the
        object turns about that axis through its own bounding-box centre. Its
        normals turn with it: a rotated chair whose normals still pointed the
        old way would be a different object, not the same one at a new angle.
        """
        sel = np.asarray(mask).astype(bool).reshape(-1)
        if sel.sum() == 0:
            raise ValueError("the mask selects no points")
        direction = np.asarray(direction, dtype=np.float32).reshape(1, 3)
        offsets = np.asarray(offsets, dtype=np.float32).reshape(-1)

        # Canonicalise once. Every step then moves the object inside one fixed
        # frame, so the untouched points really are untouched.
        canonical, meta = self.canonicalize(data_dict)
        # The shipped test transforms only translate, so a direction vector
        # survives canonicalisation unchanged. A pipeline that rotated the scene
        # would have to rotate `direction` with it.
        moving = self._mask_in_canonical(sel, canonical, meta)
        base = np.asarray(canonical["coord"], dtype=np.float32)
        normal = canonical.get("normal")
        # Taken in the canonical frame itself, so no frame conversion is needed:
        # the shipped transforms only translate, which moves pivot and points alike.
        pivot = (base[moving].min(0) + base[moving].max(0)) / 2
        out = np.empty((offsets.size, self.num_classes, int(sel.sum())), dtype=np.float32)

        for s, offset in enumerate(offsets):
            step = dict(canonical)
            step["coord"] = base.copy()
            if rotation_axis is None:
                step["coord"][moving] += direction * float(offset)
            else:
                rot = self._rotation(rotation_axis, float(offset)).astype(np.float32)
                step["coord"][moving] = (base[moving] - pivot) @ rot.T + pivot
                if normal is not None:
                    step["normal"] = np.array(normal, copy=True)
                    step["normal"][moving] = normal[moving] @ rot.T
            logits = self._predict_canonical(step, meta)
            # Masked points in ascending index order: exactly what the viewer
            # sliced out of xyz, so the two line up without a second mapping.
            out[s] = logits[sel].T
            if on_progress is not None:
                on_progress(s + 1, offsets.size)
        return out

    # -- attribution -------------------------------------------------------

    #: How a method forms its reference input. "noise" is a cloud of the same
    #: point count whose features are drawn to match the scene's own per-channel
    #: mean and standard deviation: the same amount of data, carrying none of
    #: the structure. "zeros" is the origin, which for normalised colour is mid
    #: grey and for coordinates is the canonical frame's centre.
    BASELINES = ("noise", "zeros")

    #: gradient          the raw gradient, d score / d input -- no input factor
    #: input_x_gradient  the gradient times the input itself
    #: deeplift          the gradient times (input - reference)
    #: integrated        the path integral of the gradient, reference -> input
    METHODS = ("gradient", "input_x_gradient", "deeplift", "integrated")

    #: `vanilla` named the input-times-gradient method before the two were told
    #: apart; requests still using it mean that one.
    ALIASES = {"vanilla": "input_x_gradient", "inputxgradient": "input_x_gradient",
               "grad": "gradient", "ig": "integrated"}

    def _reference(self, tensor, baseline, seed=0):
        """The reference input a method measures against, shaped like `tensor`."""
        if baseline == "zeros":
            return torch.zeros_like(tensor)
        if baseline != "noise":
            raise ValueError(f"unknown baseline {baseline!r}")
        # Seeded, so two runs of the same experiment give the same heatmap.
        generator = torch.Generator(device=tensor.device).manual_seed(seed)
        noise = torch.randn(
            tensor.shape, generator=generator, device=tensor.device, dtype=tensor.dtype
        )
        return noise * tensor.std(0, keepdim=True) + tensor.mean(0, keepdim=True)

    @contextlib.contextmanager
    def _differentiable(self):
        """
        Lets gradients through spconv layers, which otherwise drop them.

        In eval mode spconv runs its raw inference kernel (`ops.implicit_gemm`),
        which records no autograd -- so every strided, inverse or 3x3 sparse conv
        hands back no gradient, and a SpUNet's attribution only ever reaches the
        object and its immediate neighbours through the residual 1x1 paths.
        Flipping just the conv modules to training mode selects the autograd
        kernel; BatchNorm and dropout stay in eval, so the forward is unchanged.
        """
        convs = [m for m in self.model.modules()
                 if type(m).__module__.startswith("spconv") and hasattr(m, "subm")]
        for m in convs:
            m.training = True
        try:
            with torch.enable_grad():
                yield
        finally:
            for m in convs:
                m.training = False

    def _tracked_inputs(self, input_dict, mode):
        keys = ("feat", "coord") if mode == "both" else (mode,)
        tracked = []
        for key in keys:
            if key in input_dict and input_dict[key].is_floating_point():
                input_dict[key] = input_dict[key].detach().requires_grad_(True)
                tracked.append((key, input_dict[key]))
        if not tracked:
            raise ValueError(f"the model input has no differentiable {mode!r}")
        return tracked

    def _score(self, input_dict, in_object, target_class):
        """The object's mean logit for one class, and the class that was used."""
        logits = self.model(input_dict)["seg_logits"]
        cls = (
            int(target_class)
            if target_class is not None
            else int(logits[in_object].mean(0).argmax())
        )
        return logits[in_object, cls].mean(), cls

    def attribute(
        self, canonical, meta, in_object, target_class=None,
        mode="feat", method="deeplift", baseline="noise", steps=16, seed=0,
    ):
        """
        Signed per-point attribution for one class, in the scene's point order.

        Positive means the point pushed the object's mean logit for that class
        *up*; negative, down. The sign is the whole point here -- a difference of
        two classes' maps is what says "this point argues sofa rather than
        chair", and an absolute value would throw exactly that away.

        `method`:

        gradient
            the raw gradient, d score / d input. Sensitivity alone: how much the
            score would move if this point's input moved, saying nothing about
            what the input actually is.

        input_x_gradient
            the gradient times the input. Sensitivity weighted by the signal
            that is there -- which is also why a point whose features are near
            zero scores near zero however sensitive the model is to it. (This is
            what `vanilla` used to mean here; the two are not the same thing and
            are now separate.)

        deeplift
            (input - reference) x gradient, the Rescale rule's single-reference
            linear form. **Not** Captum's layer-wise propagation: Captum's
            DeepLift runs the input and the reference as a batch of two along
            dim 0, and for a point cloud dim 0 is *points*, not scenes -- it
            would concatenate two clouds into one and attribute the result.
            The two agree exactly where the model is locally linear and drift
            apart where it is not; `integrated` is the honest check.

        integrated
            Integrated gradients: the gradient averaged over `steps` points on
            the straight line from the reference to the input, times the
            difference. The rigorous version of the same question, at the cost
            of one forward and backward per step.
        """
        if mode not in ("feat", "coord", "both"):
            raise ValueError(f"unknown attribution input {mode!r}")
        method = self.ALIASES.get(method, method)
        if method not in self.METHODS:
            raise ValueError(
                f"unknown attribution method {method!r}; expected one of {', '.join(self.METHODS)}")

        input_dict = self.prepare(canonical)
        tracked = self._tracked_inputs(input_dict, mode)
        needs_reference = method in ("deeplift", "integrated")
        references = {
            key: (self._reference(x, baseline, seed) if needs_reference else None)
            for key, x in tracked
        }
        inputs = {key: x for key, x in tracked}

        with self._differentiable():
            if method == "integrated":
                # The path integral, by the trapezoid rule over `steps` points.
                totals = {key: torch.zeros_like(x) for key, x in inputs.items()}
                cls = None
                for i in range(steps):
                    alpha = (i + 0.5) / steps
                    step_dict = dict(input_dict)
                    held = []
                    for key, x in inputs.items():
                        point = (references[key] + alpha * (x - references[key]))
                        point = point.detach().requires_grad_(True)
                        step_dict[key] = point
                        held.append((key, point))
                    score, cls = self._score(step_dict, in_object, target_class)
                    grads = torch.autograd.grad(
                        score, [t for _, t in held], retain_graph=False, allow_unused=True
                    )
                    for (key, _), g in zip(held, grads):
                        if g is not None:
                            totals[key] += g.detach() / steps
                deltas = {key: inputs[key] - references[key] for key in inputs}
                parts = [(totals[key] * deltas[key]) for key in inputs]
            else:
                score, cls = self._score(input_dict, in_object, target_class)
                grads = torch.autograd.grad(
                    score, [x for _, x in tracked], retain_graph=False, allow_unused=True
                )
                parts = []
                for (key, x), g in zip(tracked, grads):
                    if g is None:
                        continue
                    if method == "gradient":
                        parts.append(g)                       # no input factor at all
                    elif method == "input_x_gradient":
                        parts.append(g * x)
                    else:
                        parts.append(g * (x - references[key]))

        if not parts:
            raise ValueError(
                f"the model's output has no gradient with respect to {mode!r}; "
                f"try mode 'coord' or 'both'"
            )
        # Sum the feature axis, keeping the sign, then sum the inputs together.
        out = torch.stack([p.sum(-1) for p in parts]).sum(0).detach().cpu().numpy()
        out = out.astype(np.float32)
        if "inverse" in meta:
            out = out[np.asarray(meta["inverse"])]
        return out, cls

    # -- saliency ----------------------------------------------------------

    def saliency(
        self, data_dict, mask, target_class=None, mode="feat",
        method="input_x_gradient", baseline="noise", steps=16,
    ):
        """
        How much each point moved the model's opinion about one object.

        `attribute` above, normalised to -1..1 by the largest magnitude present.

        **Signed**, deliberately. A point that pushes the model away from the
        class is not the same as a point it ignores, and an absolute value calls
        them both zero. The viewer colours this with a diverging ramp centred on
        nothing; normalising by the peak makes one scene's ramp comparable to
        the next without changing where zero sits.
        """
        sel = np.asarray(mask).astype(bool).reshape(-1)
        if sel.sum() == 0:
            raise ValueError("the mask selects no points")

        canonical, meta = self.canonicalize(data_dict)
        in_object = torch.from_numpy(
            self._mask_in_canonical(sel, canonical, meta)
        ).to(self.device)

        values, _ = self.attribute(
            canonical, meta, in_object, target_class=target_class,
            mode=mode, method=method, baseline=baseline, steps=steps,
        )
        peak = float(np.abs(values).max())
        if peak == 0.0:
            # Silently handing back a flat field would look like "this object
            # depends on nothing"; almost always it means the score simply has no
            # differentiable path to the chosen input.
            raise ValueError(
                f"the attribution is identically zero: the model's output has no "
                f"gradient with respect to {mode!r}. Try --saliency-input "
                f"{'coord' if mode == 'feat' else 'both'}, or check that the "
                f"chosen target class is actually produced by the head."
            )
        return values / peak

    # -- feature visualisation ---------------------------------------------

    def _feat_keys(self):
        """What the config concatenates into `feat`, in order."""
        for entry in self.cfg.data.test.test_cfg.get("post_transform", []):
            if entry.get("type") == "Collect":
                return tuple(entry.get("feat_keys", ()))
        return ()

    def feature_viz(self, target_class, num_points=4096, steps=300, lr=0.05,
                    extent=2.0, seed=0, sparsity=0.5, on_progress=None):
        """
        What does this class look like to the model?

        Activation maximisation: start from a cube of random points with random
        colours and optimise the coordinates and the colours -- nothing else --
        to maximise the mean logit for one class. The result is not a scene the
        model saw, it is the input the model most wants to call that class.

        Geometry is optimised as **occupancy on a fixed lattice**, not by moving
        points. Moving them cannot work here: the backbone turns coordinates
        into `grid_coord`, then into an integer z-order code, then into an
        argsort -- a permutation. There is no derivative of "in what order the
        points are visited" with respect to where they are.

        So the points stay put, one per voxel of a cube, and each carries a
        learnable occupancy in 0..1 that scales its features. Shape then means
        which voxels carry weight, which is differentiable because nothing is
        floored on the way. A point at occupancy 0 is not quite an empty voxel --
        it is still in the sequence the attention runs over, just with null
        features -- so read the result as "where the evidence is", not as a mesh.

        `sparsity` is what makes that a shape rather than a full cube: without
        pressure to turn voxels off, every occupancy saturates at 1.
        """
        keys = self._feat_keys()
        width = 3 * len(keys)           # color, normal and coord are all 3-wide
        if width == 0:
            raise ValueError("this config collects no `feat`, so there is nothing to optimise")
        if any(k.endswith("coord") for k in keys):
            # This config feeds the position in as a *feature*, so `feat` would
            # carry a copy of the coordinates -- and the random block built below
            # would disagree with the `coord` tensor passed beside it. Rather than
            # show the model two different positions for the same point, stop.
            # Wiring the two together is also what would make positions genuinely
            # optimisable here; see the README.
            raise ValueError(
                f"this config collects {keys} -- the position is one of the features, "
                "which feature visualisation does not wire up yet"
            )
        if self.grid_size is None:
            raise ValueError("feature visualisation needs a grid size; pass --grid-size")

        cls = int(target_class)
        if not 0 <= cls < self.num_classes:
            raise ValueError(f"class {cls} is outside this model's 0..{self.num_classes - 1}")

        # One point per voxel of a cube, so every candidate position exists from
        # the start and only its occupancy has to be found.
        side = max(2, round(num_points ** (1 / 3)))
        spacing = max(float(extent) / side, float(self.grid_size))
        axis = (torch.arange(side, device=self.device, dtype=torch.float32) - (side - 1) / 2) * spacing
        coord = torch.stack(torch.meshgrid(axis, axis, axis, indexing="ij"), dim=-1).reshape(-1, 3)
        num_points = coord.shape[0]

        g = torch.Generator(device=self.device).manual_seed(int(seed))
        feat = torch.rand((num_points, width), generator=g, device=self.device)
        for i, key in enumerate(keys):
            if key == "normal":
                block = feat[:, i * 3:i * 3 + 3] * 2 - 1
                feat[:, i * 3:i * 3 + 3] = block / block.norm(dim=1, keepdim=True).clamp(min=1e-6)
        feat = feat.requires_grad_(True)
        # Occupancy as a logit, starting at sigmoid(0) = 0.5: everything half on.
        alpha = torch.zeros(num_points, 1, device=self.device).requires_grad_(True)
        offset = torch.tensor([num_points], dtype=torch.int64, device=self.device)
        grid = torch.floor(coord.double() / self.grid_size).to(torch.int32)
        grid = grid - grid.min(dim=0).values

        opt = torch.optim.Adam([feat, alpha], lr=float(lr))
        history = []
        with self._differentiable():
            for step in range(int(steps)):
                occ = torch.sigmoid(alpha)
                logits = self.model({
                    "coord": coord, "grid_coord": grid, "feat": feat * occ, "offset": offset,
                })["seg_logits"]
                # Weighted by occupancy: a voxel that is off should not get a
                # vote on how well the class is being maximised.
                score = (logits[:, cls] * occ.squeeze(1)).sum() / occ.sum().clamp(min=1e-6)
                loss = -score + float(sparsity) * occ.mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                with torch.no_grad():
                    # Keep each block of `feat` in the range the model was fed:
                    # colour is 0..1 (NormalizeColor divides by 255), a normal is
                    # a unit vector in -1..1. Clamping the lot to 0..1 would pin
                    # the normals to one octant and never unit-length them.
                    for i, key in enumerate(keys):
                        cols = slice(i * 3, i * 3 + 3)
                        if key == "color":
                            feat[:, cols].clamp_(0.0, 1.0)
                        elif key == "normal":
                            feat[:, cols] /= feat[:, cols].norm(dim=1, keepdim=True).clamp(min=1e-6)
                history.append(float(score))
                if on_progress and (step % 10 == 0 or step + 1 == int(steps)):
                    on_progress(step + 1, int(steps), history[-1])

        occupancy = torch.sigmoid(alpha).detach().squeeze(1)
        return {
            "coord": coord.detach().float().cpu().numpy(),
            "feat": feat.detach().float().cpu().numpy(),
            "occupancy": occupancy.float().cpu().numpy(),
            "feat_keys": keys,
            "history": history,
            "class": cls,
            "side": side,
            "spacing": spacing,
            "occupied": int((occupancy > 0.5).sum()),
        }

    def _fv_cloud(self, keys, width, num_points, extent, g):
        """A noise cloud: positions in a cube, colours in 0..1, normals as units."""
        rand = lambda *shape: torch.rand(shape, generator=g, device=self.device)
        coord = (rand(num_points, 3) - 0.5) * float(extent)
        feat = rand(num_points, width)
        for i, key in enumerate(keys):
            if key == "normal":
                block = feat[:, i * 3:i * 3 + 3] * 2 - 1
                feat[:, i * 3:i * 3 + 3] = block / block.norm(dim=1, keepdim=True).clamp(min=1e-6)
        return coord, feat

    def _fv_clamp(self, feat, keys):
        """Each block back into the range the model was trained on."""
        for i, key in enumerate(keys):
            cols = slice(i * 3, i * 3 + 3)
            if key == "color":
                feat[:, cols].clamp_(0.0, 1.0)
            elif key == "normal":
                feat[:, cols] /= feat[:, cols].norm(dim=1, keepdim=True).clamp(min=1e-6)
        return feat

    def _fv_checks(self, target_class):
        cls = int(target_class)
        if not 0 <= cls < self.num_classes:
            raise ValueError(f"class {cls} is outside this model's 0..{self.num_classes - 1}")
        keys = self._feat_keys()
        width = 3 * len(keys)
        if width == 0:
            raise ValueError("this config collects no `feat`, so there is nothing to search")
        if any(k.endswith("coord") for k in keys):
            raise ValueError(f"this config collects {keys} -- position as a feature is not wired up")
        if self.grid_size is None:
            raise ValueError("feature search needs a grid size; pass --grid-size")
        return cls, keys, width

    def _fv_scorer(self, cls, offset):
        def score(c, f):
            grid = torch.floor(c.double() / self.grid_size).to(torch.int32)
            grid = grid - grid.min(dim=0).values
            out = self.model({"coord": c, "grid_coord": grid, "feat": f, "offset": offset})
            return float(out["seg_logits"][:, cls].mean())
        return score

    @torch.inference_mode()
    def feature_grow(self, target_class, seeds=10, add=4, iters=400, extent=1.0,
                     radius=0.01, max_points=4096, population=1, kind="grow",
                     jitter=0.0, saturation=12, seed=0, on_progress=None):
        """
        The opposite of `feature_prune`: build the cloud up instead of carving.

        Start from a handful of points and, each round, propose `add` new ones
        in a ball around one that is already there. Score the cloud with them,
        keep them if the class logit improved. Growth is local by construction,
        which is the point -- a point dropped anywhere in the cube would be
        noise, while a point beside an existing one extends whatever structure
        is already forming.

        `radius` is a **minimum spacing**, honoured by the whole cloud: no two
        points, seeds included, ever end up closer than that to each other. New
        points are drawn in the shell just outside it and rejected if they crowd
        anything already there, so the body grows outward at a fixed density
        instead of piling up where the score happens to like it.

        With `population` > 1 this becomes a (1, λ) evolution strategy: each
        round proposes that many *different* sets of new points, scores them
        all, and takes the best. One forward per individual.

        `kind` picks the proposal. With "plane" it stops being isotropic: each individual
        carries a candidate surface normal and draws its new points in the plane
        orthogonal to it, with `jitter` of the direction let back out of that
        plane. The winner's normal survives into the next round, mutated, so the
        orientation is searched alongside the points. Isotropic growth cannot
        build a plane -- coplanar runs are astronomically unlikely when every
        direction on the sphere is as likely as any other -- which is what makes
        a flat surface unreachable without this.

        With "shell" the plane becomes *local*, which is what a scanned object
        actually is. Measured on a real ScanNet chair voxelised at the model's
        0.02 m: 12.5 neighbours within two voxels -- what a flat surface sampled
        on that grid gives, pi * 2^2 = 12.6 -- against 6.9 for a grown blob,
        whose neighbourhoods are both half-empty and three-dimensional. So this
        mode draws a parent only from points whose disc is not yet full, takes
        the direction in that parent's own tangent plane (PCA of its
        neighbours), steps exactly `radius` instead of a random r..2r, and
        throws away a candidate landing where `saturation` points already are.
        The parent's tangent normal is also written into the point's `normal`
        feature, so the geometry and the features finally agree: elsewhere they
        are random unit vectors, a combination no scan contains.

        `radius` is also the control: set it large enough to cover the whole
        cube and the proposals stop being neighbours, which says how much of any
        gain came from locality rather than from simply having more points.
        """
        cls, keys, width = self._fv_checks(target_class)
        g = torch.Generator(device=self.device).manual_seed(int(seed))
        r = float(radius)

        def spaced(cand, pts):
            """Which candidates clear `r` from every point already placed."""
            if pts.shape[0] == 0:
                return torch.ones(cand.shape[0], dtype=torch.bool, device=self.device)
            return torch.cdist(cand, pts).min(dim=1).values >= r

        def shell(parent, k, normal=None, tight=False):
            """k points in the shell r..2r around their parents.

            With a normal, the directions are projected into its plane and then
            let `jitter` back out of it, so the body spreads as a surface.
            """
            direction = torch.randn((k, 3), generator=g, device=self.device)
            if normal is not None:
                n = normal.view(1, 3)
                direction = direction - (direction * n).sum(dim=1, keepdim=True) * n
                direction = direction + float(jitter) * torch.randn(
                    (k, 1), generator=g, device=self.device) * n
            direction /= direction.norm(dim=1, keepdim=True).clamp(min=1e-6)
            # A fixed step packs towards the full disc; a random r..2r scatters.
            span = r * 1.02 if tight else r * (1 + torch.rand(
                (k, 1), generator=g, device=self.device))
            return parent + direction * span

        def accept(cand, pts):
            """Keep candidates that clear `pts` and each other, one at a time."""
            out = []
            for i in range(cand.shape[0]):
                one = cand[i:i + 1]
                placed = pts if not out else torch.cat([pts, torch.cat(out)])
                if bool(spaced(one, placed)[0]):
                    out.append(one)
            return torch.cat(out) if out else cand[:0]

        # Seeds obey the same spacing, and grow out of one point, so the body is
        # a single cluster rather than `seeds` scattered nuclei.
        planar, local = kind == "plane", kind == "shell"
        sat = int(saturation)
        nidx = keys.index("normal") if "normal" in keys else None
        normal = None
        if planar or local:
            normal = torch.randn(3, generator=g, device=self.device)
            normal = normal / normal.norm()
        coord = torch.zeros((1, 3), device=self.device)
        guard = 0
        while coord.shape[0] < int(seeds) and guard < 200:
            parent = coord[torch.randint(0, coord.shape[0], (int(seeds),), generator=g, device=self.device)]
            coord = torch.cat([coord, accept(shell(parent, int(seeds), normal), coord)])
            guard += 1
        coord = coord[:int(seeds)]
        _, feat = self._fv_cloud(keys, width, coord.shape[0], extent, g)

        def score_of(c, f):
            n = int(c.shape[0])
            offset = torch.tensor([n], dtype=torch.int64, device=self.device)
            grid = torch.floor(c.double() / self.grid_size).to(torch.int32)
            grid = grid - grid.min(dim=0).values
            out = self.model({"coord": c, "grid_coord": grid, "feat": f, "offset": offset})
            return float(out["seg_logits"][:, cls].mean())

        def tangent(j, d):
            """Normal of point j's own neighbourhood, or None if it has too few."""
            nb = coord[d[j] <= 3 * r]
            if nb.shape[0] < 4:
                return None
            c = nb - nb.mean(dim=0, keepdim=True)
            return torch.linalg.eigh(c.T @ c)[1][:, 0]

        def propose_local(k):
            """Points on the frontier of the sheet, in their parent's tangent plane."""
            d = torch.cdist(coord, coord)
            deg = ((d > 1e-9) & (d <= 2 * r)).sum(dim=1)
            free = (deg < sat).nonzero().flatten()
            if free.numel() == 0:
                return coord[:0], feat[:0]
            pick = free[torch.randint(0, free.numel(), (k,), generator=g, device=self.device)]
            fresh, normals = [], []
            for j in pick.tolist():
                n = tangent(j, d)
                cand = shell(coord[j:j + 1], 1, n, tight=True)
                placed = coord if not fresh else torch.cat([coord] + fresh)
                near = torch.cdist(cand, placed)[0]
                if float(near.min()) < r or int((near <= 2 * r).sum()) >= sat:
                    continue        # crowds the sheet, or fills it in
                fresh.append(cand)
                normals.append(n)
            if not fresh:
                return coord[:0], feat[:0]
            fresh = torch.cat(fresh)
            fresh_feat = self._fv_clamp(
                torch.rand((fresh.shape[0], width), generator=g, device=self.device), keys)
            if nidx is not None:
                for i, n in enumerate(normals):
                    if n is not None:
                        fresh_feat[i, nidx * 3:nidx * 3 + 3] = n
            return fresh, fresh_feat

        best = score_of(coord, feat)
        history = [best]
        accepted = 0

        def propose(k, normal=None):
            parent = coord[torch.randint(0, coord.shape[0], (k,), generator=g, device=self.device)]
            fresh = accept(shell(parent, k, normal), coord)
            fresh_feat = self._fv_clamp(
                torch.rand((fresh.shape[0], width), generator=g, device=self.device), keys)
            return fresh, fresh_feat

        for it in range(int(iters)):
            if coord.shape[0] >= int(max_points):
                break
            k = int(add)
            # The population: several different sets of new points, scored, best
            # one kept. With population 1 this is the plain accept/reject climb.
            champion, champion_value, champion_normal = None, -float("inf"), normal
            lam = max(1, int(population))
            for i in range(lam):
                # Individual 0 keeps the champion's plane; the others tilt it, so
                # the orientation is searched together with the points.
                n_i = normal
                if planar and i > 0:
                    n_i = normal + 0.15 * torch.randn(3, generator=g, device=self.device)
                    n_i = n_i / n_i.norm().clamp(min=1e-6)
                fresh_coord, fresh_feat = propose_local(k) if local else propose(k, n_i)
                if fresh_coord.shape[0] == 0:
                    continue        # everything proposed crowded the cloud
                trial_coord = torch.cat([coord, fresh_coord])
                trial_feat = torch.cat([feat, fresh_feat])
                value = score_of(trial_coord, trial_feat)
                if value > champion_value:
                    champion, champion_value = (trial_coord, trial_feat), value
                    champion_normal = n_i
            if champion_value > best:
                coord, feat = champion
                normal = champion_normal
                best = champion_value
                accepted += 1
            history.append(best)
            if on_progress and ((it + 1) % 20 == 0 or it + 1 == int(iters)):
                on_progress(it + 1, int(iters), best)

        n = int(coord.shape[0])
        size = (coord.max(dim=0).values - coord.min(dim=0).values).float().cpu().numpy()
        return {
            "dims": [float(v) for v in size],
            "min_spacing": r,
            "coord": coord.float().cpu().numpy(),
            "feat": feat.float().cpu().numpy(),
            "occupancy": np.ones(n, dtype=np.float32),
            "feat_keys": keys,
            "history": history,
            "class": cls,
            "side": 0,
            "spacing": float(accepted),
            "occupied": n,
        }

    @torch.inference_mode()
    def feature_prune(self, target_class, num_points=16384, iters=300, extent=1.0,
                      radius=0.08, keep_floor=0.1, seed=0, on_progress=None):
        """
        Carve a noise cloud by throwing points away.

        Start from a dense cube of noise and bite **neighbourhoods** out of its
        boundary: pick a point on the outside, remove every kept point within
        `radius` of it, score the cloud without them, keep the cut if the class
        logit went up. The points are genuinely gone, not zeroed.

        Removing a *region* is the part that matters. Deleting scattered points
        leaves the survivors just as random as before -- measured, it buys
        nothing -- because a per-point segmentation model reads the local
        neighbourhood of each voxel, and scattering holes through a cloud does
        not change what those neighbourhoods look like. Carving from the
        boundary does: it leaves faces and edges, which is what a surface scan
        actually is, and what the model was trained on.

        `keep_floor` is the brake. Without it the search would happily shrink to
        the three luckiest points, whose mean logit is high and whose meaning is
        nil.
        """
        cls, keys, width = self._fv_checks(target_class)
        g = torch.Generator(device=self.device).manual_seed(int(seed))
        coord, feat = self._fv_cloud(keys, width, num_points, extent, g)

        def score_of(idx):
            """Mean logit, and each surviving point's own logit for the class."""
            n = int(idx.numel())
            offset = torch.tensor([n], dtype=torch.int64, device=self.device)
            c = coord[idx]
            grid = torch.floor(c.double() / self.grid_size).to(torch.int32)
            grid = grid - grid.min(dim=0).values
            out = self.model({"coord": c, "grid_coord": grid, "feat": feat[idx], "offset": offset})
            per_point = out["seg_logits"][:, cls]
            return float(per_point.mean()), per_point

        kept = torch.arange(num_points, device=self.device)
        best, _ = score_of(kept)
        history = [best]
        floor = max(16, int(num_points * float(keep_floor)))
        accepted = 0
        r2 = float(radius) ** 2

        for it in range(int(iters)):
            pts = coord[kept]
            # Bite from the outside: the candidate centre is drawn from the
            # points furthest from the centroid, so the cube is carved rather
            # than hollowed out.
            d = ((pts - pts.mean(dim=0)) ** 2).sum(dim=1)
            shell = torch.topk(d, max(1, int(kept.numel() * 0.3))).indices
            centre = pts[shell[torch.randint(0, shell.numel(), (1,), generator=g, device=self.device)]]

            gone = ((pts - centre) ** 2).sum(dim=1) <= r2
            if int(gone.sum()) == 0 or kept.numel() - int(gone.sum()) < floor:
                continue
            trial = kept[~gone]
            value, _ = score_of(trial)
            if value > best:
                kept, best = trial, value
                accepted += 1
            history.append(best)
            if on_progress and ((it + 1) % 20 == 0 or it + 1 == int(iters)):
                on_progress(it + 1, int(iters), best)

        idx = kept.cpu().numpy()
        occupancy = np.zeros(num_points, dtype=np.float32)
        occupancy[idx] = 1.0
        return {
            "coord": coord.float().cpu().numpy(),
            "feat": feat.float().cpu().numpy(),
            "occupancy": occupancy,
            "feat_keys": keys,
            "history": history,
            "class": cls,
            "side": 0,
            "spacing": float(accepted),
            "occupied": int(idx.size),
        }

    @torch.inference_mode()
    def feature_es(self, target_class, num_points=4096, iters=150, extent=2.0,
                   sigma=0.05, lr=0.3, population=20, seed=0, on_progress=None):
        """
        Natural evolution strategies, where the hill climb stalls.

        A (1+1) climb only ever asks "better or worse", which carries one bit per
        forward -- hopeless across tens of thousands of coordinates. This draws a
        population of perturbations instead, in antithetic pairs, and combines
        them weighted by *how much* each one helped. That is an estimate of the
        gradient built only from forward passes, which is the whole point: the
        real gradient does not exist here because position reaches the backbone
        as an integer index and a sort order.

        Costs `population` forwards per step, so it is slower per step than the
        climb and very much faster per unit of progress.
        """
        cls, keys, width = self._fv_checks(target_class)
        g = torch.Generator(device=self.device).manual_seed(int(seed))
        coord, feat = self._fv_cloud(keys, width, num_points, extent, g)
        offset = torch.tensor([num_points], dtype=torch.int64, device=self.device)
        score = self._fv_scorer(cls, offset)

        pairs = max(1, int(population) // 2)
        history = [score(coord, feat)]
        for it in range(int(iters)):
            noise_c, noise_f, rewards = [], [], []
            for _ in range(pairs):
                nc = torch.randn(coord.shape, generator=g, device=self.device)
                nf = torch.randn(feat.shape, generator=g, device=self.device)
                # Antithetic: the same perturbation both ways, which cancels most
                # of the variance in the estimate for no extra draw.
                for sign in (1.0, -1.0):
                    trial_f = self._fv_clamp(feat + sign * sigma * nf, keys)
                    rewards.append(score(coord + sign * sigma * nc, trial_f))
                noise_c.append(nc)
                noise_f.append(nf)

            r = torch.tensor(rewards, device=self.device).view(pairs, 2)
            # Standardised, so the step size does not ride on the logit's scale.
            adv = (r[:, 0] - r[:, 1]) / 2
            adv = (adv - adv.mean()) / adv.std().clamp(min=1e-8)
            gc = torch.zeros_like(coord)
            gf = torch.zeros_like(feat)
            for i in range(pairs):
                gc += adv[i] * noise_c[i]
                gf += adv[i] * noise_f[i]
            # Step proportional to sigma, along the mean estimated direction. The
            # textbook lr/(n*sigma) assumes a small lr; here it put 1.8 m of
            # motion per iteration into a 2 m cube and blew the cloud apart.
            scale = float(lr) * float(sigma) / pairs
            coord = coord + scale * gc
            feat = self._fv_clamp(feat + scale * gf, keys)

            history.append(score(coord, feat))
            if on_progress and ((it + 1) % 10 == 0 or it + 1 == int(iters)):
                on_progress(it + 1, int(iters), history[-1])

        return {
            "coord": coord.float().cpu().numpy(),
            "feat": feat.float().cpu().numpy(),
            "occupancy": np.ones(num_points, dtype=np.float32),
            "feat_keys": keys,
            "history": history,
            "class": cls,
            "side": 0,
            "spacing": float(sigma),
            "occupied": int(num_points),
        }

    @torch.inference_mode()
    def feature_search(self, target_class, num_points=4096, iters=600, extent=2.0,
                       sigma=0.05, colour_sigma=0.05, fraction=0.05, seed=0,
                       on_progress=None):
        """
        The same question as `feature_viz`, asked without gradients.

        A (1+1) hill climb: jitter a slice of the cloud -- positions and colours
        -- keep the change if the class logit went up, throw it away if it did
        not. One forward pass per step and no backward at all, which is what
        makes it work where the gradient does not: positions reach the backbone
        only as integer voxel indices and a sort order, and neither has a
        derivative, but both respond perfectly well to simply being tried.

        The step size follows the 1/5th rule -- grow it while changes are being
        accepted, shrink it when they stop landing -- so a run does not have to
        be told how far to move.
        """
        cls = int(target_class)
        if not 0 <= cls < self.num_classes:
            raise ValueError(f"class {cls} is outside this model's 0..{self.num_classes - 1}")
        keys = self._feat_keys()
        width = 3 * len(keys)
        if width == 0:
            raise ValueError("this config collects no `feat`, so there is nothing to search")
        if any(k.endswith("coord") for k in keys):
            raise ValueError(f"this config collects {keys} -- position as a feature is not wired up")
        if self.grid_size is None:
            raise ValueError("feature search needs a grid size; pass --grid-size")

        g = torch.Generator(device=self.device).manual_seed(int(seed))
        rand = lambda *shape: torch.rand(shape, generator=g, device=self.device)
        coord = (rand(num_points, 3) - 0.5) * float(extent)
        feat = rand(num_points, width)
        for i, key in enumerate(keys):
            if key == "normal":
                block = feat[:, i * 3:i * 3 + 3] * 2 - 1
                feat[:, i * 3:i * 3 + 3] = block / block.norm(dim=1, keepdim=True).clamp(min=1e-6)
        offset = torch.tensor([num_points], dtype=torch.int64, device=self.device)

        def score_of(c, f):
            grid = torch.floor(c.double() / self.grid_size).to(torch.int32)
            grid = grid - grid.min(dim=0).values
            logits = self.model({"coord": c, "grid_coord": grid, "feat": f, "offset": offset})
            return float(logits["seg_logits"][:, cls].mean())

        best = score_of(coord, feat)
        history = [best]
        step = float(sigma)
        accepted = 0
        window = 20

        for it in range(int(iters)):
            # Mutate a slice, not the whole cloud: a change small enough to be
            # judged is a change to a few points.
            k = max(1, int(num_points * float(fraction)))
            idx = torch.randint(0, num_points, (k,), generator=g, device=self.device)
            trial_coord, trial_feat = coord.clone(), feat.clone()
            trial_coord[idx] += torch.randn((k, 3), generator=g, device=self.device) * step
            trial_feat[idx] += torch.randn((k, width), generator=g, device=self.device) * float(colour_sigma)
            for i, key in enumerate(keys):
                cols = slice(i * 3, i * 3 + 3)
                if key == "color":
                    trial_feat[:, cols].clamp_(0.0, 1.0)
                elif key == "normal":
                    trial_feat[:, cols] /= trial_feat[:, cols].norm(dim=1, keepdim=True).clamp(min=1e-6)

            trial = score_of(trial_coord, trial_feat)
            if trial > best:
                coord, feat, best = trial_coord, trial_feat, trial
                accepted += 1
            history.append(best)

            if (it + 1) % window == 0:
                # 1/5th rule: too many accepts means the step is timid.
                step = min(step * 1.3, float(extent) / 4) if accepted > window / 5 else max(step / 1.3, 1e-4)
                accepted = 0
            if on_progress and ((it + 1) % 25 == 0 or it + 1 == int(iters)):
                on_progress(it + 1, int(iters), best)

        return {
            "coord": coord.float().cpu().numpy(),
            "feat": feat.float().cpu().numpy(),
            "occupancy": np.ones(num_points, dtype=np.float32),
            "feat_keys": keys,
            "history": history,
            "class": cls,
            "side": 0,
            "spacing": float(step),
            "occupied": int(num_points),
        }

    # -- ablation ----------------------------------------------------------

    def ablation(
        self, data_dict, mask, class_a, class_b, remove=0,
        mode="feat", method="deeplift", baseline="noise", steps=16,
    ):
        """
        Does an object stop being a sofa if you take away the points that argue
        it is one?

        Attributes the object's mean logit for `class_a` and for `class_b`,
        subtracts the two maps, deletes the `remove` object points that argue
        hardest for A over B, and segments the scene again without them. What
        comes back is both heatmaps, their difference, which points went, and
        the object's mean probability for each class before and after -- so the
        claim "A turned into B" is a number, not an impression.

        The MNIST original erased pixels; here the points genuinely leave the
        cloud, which is the same operation for a sparse representation. The
        scene is re-canonicalised for the second pass, because removing points
        changes the voxel grid and pretending otherwise would score a cloud the
        model was never given.
        """
        # Resolve an alias once, here, so what comes back names what actually ran.
        method = self.ALIASES.get(method, method)
        sel = np.asarray(mask).astype(bool).reshape(-1)
        object_idx = np.flatnonzero(sel)
        if object_idx.size == 0:
            raise ValueError("the mask selects no points")
        remove = int(max(0, min(remove, object_idx.size)))

        canonical, meta = self.canonicalize(data_dict)
        in_object = torch.from_numpy(
            self._mask_in_canonical(sel, canonical, meta)
        ).to(self.device)

        common = dict(mode=mode, method=method, baseline=baseline, steps=steps)
        attr_a, cls_a = self.attribute(canonical, meta, in_object, target_class=class_a, **common)
        attr_b, cls_b = self.attribute(canonical, meta, in_object, target_class=class_b, **common)
        diff = attr_a - attr_b

        # Only the object's own points are candidates: removing scene points
        # would be a different experiment (and a much easier way to break a
        # prediction).
        order = object_idx[np.argsort(-diff[object_idx], kind="stable")]
        removed = order[:remove]

        before = self._object_probs(self._predict_canonical(canonical, meta), sel, (cls_a, cls_b))

        keep = np.ones(sel.shape[0], dtype=bool)
        keep[removed] = False
        after = None
        if remove > 0:
            reduced = {
                k: (v[keep] if isinstance(v, np.ndarray) and v.shape[:1] == sel.shape else v)
                for k, v in copy.deepcopy(data_dict).items()
            }
            logits_after = self.predict(reduced)
            after = self._object_probs(logits_after, sel[keep], (cls_a, cls_b))

        return {
            "method": method,
            "attribution_a": attr_a,
            "attribution_b": attr_b,
            "attribution_diff": diff.astype(np.float32),
            "removed": removed.astype(np.int64),
            "class_a": cls_a,
            "class_b": cls_b,
            "object_points": int(object_idx.size),
            "before": before,
            "after": after,
        }

    @staticmethod
    def _object_probs(logits, sel, classes):
        """Mean softmax probability over an object's points, per class asked for."""
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        rows = probs[sel]
        mean = rows.mean(axis=0)
        return {
            "per_class": {int(c): float(mean[int(c)]) for c in classes},
            "label": int(np.bincount(rows.argmax(axis=1), minlength=mean.shape[0]).argmax()),
            "points": int(rows.shape[0]),
        }
