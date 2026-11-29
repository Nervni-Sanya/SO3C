"""
Test — the build_notebooks CLI (plan_2026-10-10 C3).

Every committed notebook embeds the code it was built from, which is the
provenance of its kernel's results; rebuilding one that already ran rewrites
that record. Before C3, main() rebuilt every notebook on any invocation,
--help included. These tests point NB_DIR at a temporary directory, so the
committed notebooks are never touched.
"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import pytest

import benchmarks.build_notebooks as B

ROOT = pathlib.Path(__file__).resolve().parents[1]


@pytest.fixture
def nb_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(B, "NB_DIR", tmp_path)
    return tmp_path


def _written(d):
    return sorted(p.name for p in d.iterdir())


def test_no_arguments_writes_nothing(nb_dir) -> None:
    assert B.main([]) == 0
    assert _written(nb_dir) == []


def test_help_writes_nothing(nb_dir) -> None:
    with pytest.raises(SystemExit) as e:
        B.main(["--help"])
    assert e.value.code == 0
    assert _written(nb_dir) == []


def test_list_writes_nothing_and_names_every_notebook(nb_dir, capsys) -> None:
    assert B.main(["--list"]) == 0
    assert _written(nb_dir) == []
    names = capsys.readouterr().out.split()
    assert "k64_headline120_seed0" in names and "cuda_diag" in names
    # every name is the stem of a committed notebook, so --only is predictable
    for n in names:
        assert (ROOT / "notebooks" / ("kaggle_%s.ipynb" % n)).exists(), n


def test_only_writes_exactly_the_named_notebooks(nb_dir) -> None:
    assert B.main(["--only", "cuda_diag", "width_profile"]) == 0
    written = [n for n in _written(nb_dir) if n.endswith(".ipynb")]
    assert written == ["kaggle_cuda_diag.ipynb", "kaggle_width_profile.ipynb"]


def test_unknown_name_writes_nothing(nb_dir) -> None:
    with pytest.raises(SystemExit) as e:
        B.main(["--only", "cuda_diag", "no_such_notebook"])
    assert e.value.code == 2
    assert _written(nb_dir) == []


def _assigned_list(nb_path, name):
    """The literal list a notebook cell assigns to `name`."""
    import ast
    import json
    for c in json.loads(nb_path.read_text(encoding="utf-8"))["cells"]:
        if c["cell_type"] != "code":
            continue
        for node in ast.parse("".join(c["source"])).body:
            if (isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
                    and node.targets[0].id == name):
                return ast.literal_eval(node.value)
    return None


def test_representation_screen_pairs_with_the_stored_control(nb_dir) -> None:
    """Plan C6: each arm's command is the 10-05 control's, as committed in its
    notebook, plus exactly the arm's flags; only R1 carries the pairing check."""
    import json
    control = _assigned_list(ROOT / "notebooks" / "kaggle_probe_screen_base.ipynb", "BASE")
    assert control and "--compile" in control
    for tag, flags, _, _, check in B.REPR_SCREEN_RUNS:
        assert B.main(["--only", "probe_screen_" + tag]) == 0
        nb = nb_dir / ("kaggle_probe_screen_%s.ipynb" % tag)
        assert _assigned_list(nb, "CONTROL_BASE") == control, tag
        assert _assigned_list(nb, "BASE") == control + flags, tag
        text = nb.read_text(encoding="utf-8")
        assert ("Pairing check" in text) == check, tag
        meta = json.loads((nb_dir / ("kernel-metadata-probe-screen-%s.json" % tag)).read_text())
        assert meta["id"] == "nsanya/so3c-probe-screen-" + tag
    assert [r[4] for r in B.REPR_SCREEN_RUNS].count(True) == 1


def test_pairing_check_needs_the_control(nb_dir) -> None:
    with pytest.raises(ValueError):
        B.build_probe_screen("", "x", [], (0,), 1.0, pairing_check=True)


def test_pinned_long_control_is_the_long_base_plus_keep_best(nb_dir) -> None:
    """Plan phase 2: the same-stack long control is the committed long base's
    command plus --keep-best, and the pair-latent arm is that plus exactly
    --pair-latent 8, both on the pinned T4 / torch 2.11 setup."""
    import json
    base = _assigned_list(ROOT / "notebooks" / "kaggle_long_seeds_base_s0.ipynb", "BASE")
    assert base and "--compile" in base
    extras = {"base211": [], "pairlat211": ["--pair-latent", "8"],
              "pairlab211": ["--pair-lab"]}
    runs = [(t, s, extras[t]) for t in extras for s in (0, 1)]
    for tag, seed, extra in runs:
        assert B.main(["--only", "long_seeds_%s_s%d" % (tag, seed)]) == 0
        nb = nb_dir / ("kaggle_long_seeds_%s_s%d.ipynb" % (tag, seed))
        assert _assigned_list(nb, "BASE") == base + ["--keep-best"] + extra
        text = "".join("".join(c["source"]) for c in
                       json.loads(nb.read_text(encoding="utf-8"))["cells"])
        assert 'WANT = "2.11.0+cu128"' in text, "not the pinned setup"
        assert "ensure_torch_for_this_gpu" not in text, "the unpinned setup is still there"


def test_fresh_control_is_the_stored_controls_command(nb_dir) -> None:
    """The fresh control (R1's pairing check failed) runs exactly the 10-05
    control's command, and compares its seed 0 with the check's rerun."""
    import json
    control = _assigned_list(ROOT / "notebooks" / "kaggle_probe_screen_base.ipynb", "BASE")
    assert B.main(["--only", "probe_screen_base1010"]) == 0
    nb = nb_dir / "kaggle_probe_screen_base1010.ipynb"
    assert _assigned_list(nb, "BASE") == control
    rerun = _assigned_list(nb, "CHECK_RERUN")
    assert rerun and len(rerun) == 2
    text = "".join("".join(c["source"]) for c in
                   json.loads(nb.read_text(encoding="utf-8"))["cells"])
    assert "Pairing check" not in text and "CONTROL_TEST" not in text


def test_k64_pair_lab_runs_are_the_60_epoch_headline_plus_pair_lab(nb_dir) -> None:
    """Window 2026-10-17: the K=64 pair-feature runs are the committed
    60-epoch headline's command plus exactly --keep-best --pair-lab, 60
    epochs, seeds 0 and 1, on the pinned T4 / torch 2.11 setup."""
    import json
    base = _assigned_list(ROOT / "notebooks" / "kaggle_k64_headline60_seed0.ipynb", "BASE")
    assert base and "--compile" in base and "64" in base
    for seed in (0, 1):
        assert B.main(["--only", "k64_pairlab60_seed%d" % seed]) == 0
        nb = nb_dir / ("kaggle_k64_pairlab60_seed%d.ipynb" % seed)
        assert _assigned_list(nb, "BASE") == base + ["--keep-best", "--pair-lab"]
        text = "".join("".join(c["source"]) for c in
                       json.loads(nb.read_text(encoding="utf-8"))["cells"])
        assert "TAG, SEED, EPOCHS = 'pairlab60', %d, 60" % seed in text
        assert 'WANT = "2.11.0+cu128"' in text and "ensure_torch_for_this_gpu" not in text
        meta = json.loads((nb_dir / ("kernel-metadata-k64-pairlab60-seed%d.json" % seed)).read_text())
        assert meta["id"] == "nsanya/so3c-k64-pairlab60-seed%d" % seed


def test_k64_two_card_runs_are_the_60_epoch_headline_plus_their_flags(nb_dir) -> None:
    """Window 2026-10-17, two seeds per kernel (one per T4): the pair-feature
    arm and its same-stack control are the committed 60-epoch headline's
    command plus exactly their flags, seeds 0 and 1, 60 epochs, pinned."""
    import json
    base = _assigned_list(ROOT / "notebooks" / "kaggle_k64_headline60_seed0.ipynb", "BASE")
    for tag, extra in (("pairlab60", ["--keep-best", "--pair-lab"]), ("base60", ["--keep-best"])):
        assert B.main(["--only", "k64_%s_seeds01" % tag]) == 0
        nb = nb_dir / ("kaggle_k64_%s_seeds01.ipynb" % tag)
        assert _assigned_list(nb, "BASE") == base + extra, tag
        text = "".join("".join(c["source"]) for c in
                       json.loads(nb.read_text(encoding="utf-8"))["cells"])
        assert "TAG, SEEDS, EPOCHS, MAX_SECONDS = %r, [0, 1], 60, 39000" % tag in text
        assert 'WANT = "2.11.0+cu128"' in text and "ensure_torch_for_this_gpu" not in text
        assert "CUDA_VISIBLE_DEVICES" in text and "PARALLEL" in text
        meta = json.loads((nb_dir / ("kernel-metadata-k64-%s-seeds01.json" % tag)).read_text())
        assert meta["id"] == "nsanya/so3c-k64-%s-seeds01" % tag


def test_k64_flow_off_is_pairlab60_plus_flow_T0_read_against_pairlab60(nb_dir) -> None:
    """2026-11-25: the flow-off ablation changes exactly --flow-T 0 and
    embeds the reading and five-arm seed-spread pool fixed before the push."""
    import json
    pairlab60 = _assigned_list(ROOT / "notebooks" / "kaggle_k64_pairlab60_seeds01.ipynb", "BASE")
    assert B.main(["--only", "k64_pairlab60flowoff_seeds01"]) == 0
    nb = nb_dir / "kaggle_k64_pairlab60flowoff_seeds01.ipynb"
    assert _assigned_list(nb, "BASE") == pairlab60 + ["--flow-T", "0"]
    text = "".join("".join(c["source"]) for c in
                   json.loads(nb.read_text(encoding="utf-8"))["cells"])
    assert "TAG, SEEDS, EPOCHS, MAX_SECONDS = 'pairlab60flowoff', [0, 1], 60, 39000" in text
    assert repr(B.FLOW_OFF_RULE) in text
    assert repr(B._k64_pooled_sd_all()) in text
    for row in B._k64_references()["pairlab60"]:
        assert repr(row["auc"]) in text
    sd, df = B._k64_pooled_sd_all()
    assert abs(sd - 0.00019) < 1e-5 and df == 6
    meta = json.loads((nb_dir / "kernel-metadata-k64-pairlab60flowoff-seeds01.json").read_text())
    assert meta["id"] == "nsanya/so3c-k64-pairlab60flowoff-seeds01"
    assert meta["kernel_sources"] == ["nsanya/so3c-data-prep-k-128"]


def test_k64_pair_lab_continuation_resumes_the_60_epoch_runs(nb_dir) -> None:
    """The 60 -> 120 continuation runs the two-card pair-feature command with
    --epochs 120 and embeds exactly the committed epoch-60 checkpoints."""
    import hashlib
    import json
    base = _assigned_list(ROOT / "notebooks" / "kaggle_k64_pairlab60_seeds01.ipynb", "BASE")
    assert B.main(["--only", "k64_pairlab120_seeds01"]) == 0
    nb = nb_dir / "kaggle_k64_pairlab120_seeds01.ipynb"
    assert _assigned_list(nb, "BASE") == base
    text = "".join("".join(c["source"]) for c in
                   json.loads(nb.read_text(encoding="utf-8"))["cells"])
    assert "TAG, SEEDS, EPOCHS, MAX_SECONDS = 'pairlab120', [0, 1], 120, 39000" in text
    for s in (0, 1):
        pt = next((ROOT / "results_k64" / "pairlab60" / ("seed%d" % s)).glob("*.pt"))
        assert hashlib.sha256(pt.read_bytes()).hexdigest() in text, s


def test_probe_queue_is_the_stored_control_command_plus_each_jobs_flags(nb_dir) -> None:
    """The 2026-10-18 pair-feature ablation: one two-card queue kernel whose
    command is the committed 10-05 probe control's, each job adding exactly
    --pair-lab --pair-lab-set mass|frame, seeds 0-2 per arm, interleaved."""
    import json
    control = _assigned_list(ROOT / "notebooks" / "kaggle_probe_screen_base.ipynb", "BASE")
    assert B.main(["--only", "probe_queue_ablation_pairlab"]) == 0
    nb = nb_dir / "kaggle_probe_queue_ablation_pairlab.ipynb"
    assert _assigned_list(nb, "BASE") == control
    text = "".join("".join(c["source"]) for c in
                   json.loads(nb.read_text(encoding="utf-8"))["cells"])
    jobs = [j for tag, js, _ in B.PROBE_QUEUES if tag == "ablation-pairlab" for j in js]
    assert [(a, f[-1], s) for a, f, s in jobs[:6]] == [
        (arm, sub, s) for s in (0, 1, 2) for arm, sub in (("pairlab_mass", "mass"), ("pairlab_frame", "frame"))]
    assert all(f[:2] == ["--pair-lab", "--pair-lab-set"] for _, f, _ in jobs[:6])
    # the in-kernel anchors come last: the full feature set and the control
    assert jobs[6:] == [("pairlab_full", ["--pair-lab"], 3), ("control", [], 3)]
    assert 'WANT = "2.11.0+cu128"' in text and "CUDA_VISIBLE_DEVICES" in text
    meta = json.loads((nb_dir / "kernel-metadata-probe-queue-ablation-pairlab.json").read_text())
    assert meta["id"] == "nsanya/so3c-probe-queue-ablation-pairlab"


def test_deltaz_probe_queue_reads_against_every_float32_probe_reference(nb_dir) -> None:
    """2026-11-08, the follow-up the 10-18 ablation left open: ln Delta + ln z
    only, which can form neither ln kT nor ln m^2 (no momentum scale). The
    committed probe control command plus --pair-lab --pair-lab-set delta_z at
    seeds 0-3, then a full --pair-lab run and a control at seed 4 as in-kernel
    anchors. The reading pools every earlier float32 probe control and full
    --pair-lab run (seven each) with the anchors, and the summary reads the
    arms this queue runs, not the 10-18 pair."""
    import json
    control = _assigned_list(ROOT / "notebooks" / "kaggle_probe_screen_base.ipynb", "BASE")
    assert B.main(["--only", "probe_queue_deltaz_pairlab"]) == 0
    nb = nb_dir / "kaggle_probe_queue_deltaz_pairlab.ipynb"
    assert _assigned_list(nb, "BASE") == control
    text = "".join("".join(c["source"]) for c in json.loads(nb.read_text(encoding="utf-8"))["cells"])
    ((js, budget),) = [(j, h) for tag, j, h in B.PROBE_QUEUES if tag == "deltaz-pairlab"]
    assert js == [("pairlab_delta_z", ["--pair-lab", "--pair-lab-set", "delta_z"], s) for s in (0, 1, 2, 3)] + [
        ("pairlab_full", ["--pair-lab"], 4), ("control", [], 4)]
    assert budget <= 2.5
    refs = B._probe_references_all()
    assert {k: len(v) for k, v in refs.items()} == {"control": 7, "pairlab": 7, "frame": 3, "mass": 3}
    for rows in refs.values():
        for auc, _ in rows:
            assert repr(auc) in text
    assert "ARMS = " in text and "carries the gain" in text
    assert 'for arm in ("pairlab_mass", "pairlab_frame")' not in text
    assert 'WANT = "2.11.0+cu128"' in text and "CUDA_VISIBLE_DEVICES" in text
    meta = json.loads((nb_dir / "kernel-metadata-probe-queue-deltaz-pairlab.json").read_text())
    assert meta["id"] == "nsanya/so3c-probe-queue-deltaz-pairlab"
    assert meta["kernel_sources"] == ["nsanya/so3c-data-prep-k-128"]


def test_long_two_card_arms_are_pairlab211_plus_their_flags(nb_dir) -> None:
    """Window 2026-10-24: the pair latent and w64s24 on top of --pair-lab at
    the K=32 long schedule are the committed pairlab211 command plus exactly
    the arm's flags (the width flags as in the committed w64s24 run), seeds 0
    and 1 in one two-card kernel each, pinned, read against pairlab211."""
    import json
    pairlab = _assigned_list(ROOT / "notebooks" / "kaggle_long_seeds_pairlab211_s0.ipynb", "BASE")
    long_base = _assigned_list(ROOT / "notebooks" / "kaggle_long_seeds_base_s0.ipynb", "BASE")
    width = _assigned_list(ROOT / "notebooks" / "kaggle_long_seeds_w64s24_s0.ipynb", "BASE")
    assert pairlab == long_base + ["--keep-best", "--pair-lab"]
    assert width[:len(long_base)] == long_base
    extras = {"pairlatlab211": ["--pair-latent", "8"], "w64s24lab211": width[len(long_base):]}
    assert extras["w64s24lab211"] == ["--act-hidden", "64", "--msg-dim", "24", "--scalar-dim", "24"]
    assert [t for t, _, _ in B.LONG_DUAL_RUNS] == ["pairlatlab211", "w64s24lab211"]   # run order
    for tag, extra in extras.items():
        assert B.main(["--only", "long_%s_seeds01" % tag]) == 0
        nb = nb_dir / ("kaggle_long_%s_seeds01.ipynb" % tag)
        assert _assigned_list(nb, "BASE") == pairlab + extra, tag
        text = "".join("".join(c["source"]) for c in
                       json.loads(nb.read_text(encoding="utf-8"))["cells"])
        assert "TAG, SEEDS, EPOCHS = %r, [0, 1], 60" % tag in text
        assert 'OUT = "/kaggle/working/results_long_seeds/" + TAG' in text
        assert 'WANT = "2.11.0+cu128"' in text and "ensure_torch_for_this_gpu" not in text
        assert "CUDA_VISIBLE_DEVICES" in text and "PARALLEL" in text
        assert "REFS, RULE = " in text and repr(B.LONG_DUAL_RULE) in text
        assert "POOLED_SD, POOLED_DF = %r" % (B._long_pooled_sd(),) in text
        assert '"--seed", str(SEEDS[i])' in text   # the smoke checks each seed's own init
        for row in B._long_references()["pairlab211"]:
            assert repr(row["auc"]) in text
        meta = json.loads((nb_dir / ("kernel-metadata-long-%s-seeds01.json" % tag)).read_text())
        assert meta["id"] == "nsanya/so3c-long-%s-seeds01" % tag
        assert meta["kernel_sources"] == ["nsanya/so3c-data-prep-k-128"]


def test_k64_pair_latent_confirmation_and_its_finish(nb_dir) -> None:
    """Window 2026-10-24: the K=64 confirmation of the pair latent is the
    committed two-card pairlab60 command plus exactly --pair-latent 8, and its
    finish kernel runs the same command and horizon, mounting the first
    kernel's output and reading the result against pairlab60."""
    import json
    pairlab60 = _assigned_list(ROOT / "notebooks" / "kaggle_k64_pairlab60_seeds01.ipynb", "BASE")
    assert B.main(["--only", "k64_pairlatlab60_seeds01", "k64_pairlatlab60_finish_seeds01"]) == 0
    run = nb_dir / "kaggle_k64_pairlatlab60_seeds01.ipynb"
    fin = nb_dir / "kaggle_k64_pairlatlab60_finish_seeds01.ipynb"
    assert _assigned_list(run, "BASE") == pairlab60 + ["--pair-latent", "8"]
    assert _assigned_list(fin, "BASE") == _assigned_list(run, "BASE")
    texts = {n: "".join("".join(c["source"]) for c in
                        json.loads(n.read_text(encoding="utf-8"))["cells"]) for n in (run, fin)}
    assert "TAG, SEEDS, EPOCHS, MAX_SECONDS = 'pairlatlab60', [0, 1], 60, 39000" in texts[run]
    assert "TAG, SEEDS, EPOCHS, MAX_SECONDS = 'pairlatlab60', [0, 1], 60, 39000" in texts[fin]
    for text in texts.values():
        assert '"--seed", str(' in text and 'WANT = "2.11.0+cu128"' in text
    assert "--resume" in texts[fin] and "st[\"epoch\"] >= EPOCHS" in texts[fin]
    assert "REFS, RULE, RULE_REF = " in texts[fin] and repr(B.K64_CONFIRM_RULE) in texts[fin]
    for row in B._k64_references()["pairlab60"]:
        assert repr(row["auc"]) in texts[fin]
    meta = json.loads((nb_dir / "kernel-metadata-k64-pairlatlab60-finish-seeds01.json").read_text())
    assert meta["id"] == "nsanya/so3c-k64-pairlatlab60-finish-seeds01"
    assert meta["kernel_sources"] == ["nsanya/so3c-data-prep-k-128", "nsanya/so3c-k64-pairlatlab60-seeds01"]
    meta = json.loads((nb_dir / "kernel-metadata-k64-pairlatlab60-seeds01.json").read_text())
    assert meta["id"] == "nsanya/so3c-k64-pairlatlab60-seeds01"


def test_fp64_probe_queue_pairs_each_seed_and_reads_by_its_rule(nb_dir) -> None:
    """2026-10-25: the float64 pair-feature screen is the committed probe
    control command plus --pair-lab, with and without --pair-lab-fp64, the two
    started together at each of seeds 0-2, then four one-epoch pair-latent
    compile probes; its summary reads by FP64_RULE."""
    import json
    control = _assigned_list(ROOT / "notebooks" / "kaggle_probe_screen_base.ipynb", "BASE")
    assert B.main(["--only", "probe_queue_fp64_pairlab"]) == 0
    nb = nb_dir / "kaggle_probe_queue_fp64_pairlab.ipynb"
    assert _assigned_list(nb, "BASE") == control
    text = "".join("".join(c["source"]) for c in json.loads(nb.read_text(encoding="utf-8"))["cells"])
    (js,) = [j for tag, j, _ in B.PROBE_QUEUES if tag == "fp64-pairlab"]
    assert [(a, s) for a, _, s in js[:6]] == [(a, s) for s in (0, 1, 2) for a in ("pairlab_fp64", "pairlab_f32")]
    assert all(f == ["--pair-lab", "--pair-lab-fp64"] for a, f, _ in js[:6] if a == "pairlab_fp64")
    assert all(f == ["--pair-lab"] for a, f, _ in js[:6] if a == "pairlab_f32")
    assert all("--pair-latent" in f and f[-4:] == ["--epochs", "1", "--max-train-samples", "20000"]
               for _, f, _ in js[6:]) and len(js) == 10
    assert "REFS, RULE = " in text and repr(B.FP64_RULE) in text and "carries the gain" not in text
    for x in B._probe_references_fp64()["pairlab"]:
        assert repr(x) in text
    meta = json.loads((nb_dir / "kernel-metadata-probe-queue-fp64-pairlab.json").read_text())
    assert meta["id"] == "nsanya/so3c-probe-queue-fp64-pairlab"


def test_flow_off_probe_queue_pairs_on_and_off_per_seed(nb_dir) -> None:
    """2026-11-25: four same-seed flow-off/on pairs on the probe protocol,
    read in-kernel by the rule fixed before the push."""
    import json
    control = _assigned_list(ROOT / "notebooks" / "kaggle_probe_screen_base.ipynb", "BASE")
    assert B.main(["--only", "probe_queue_flowoff_pairlab"]) == 0
    nb = nb_dir / "kaggle_probe_queue_flowoff_pairlab.ipynb"
    assert _assigned_list(nb, "BASE") == control
    text = "".join("".join(c["source"]) for c in
                   json.loads(nb.read_text(encoding="utf-8"))["cells"])
    ((jobs, budget),) = [(j, h) for tag, j, h in B.PROBE_QUEUES if tag == "flowoff-pairlab"]
    assert jobs == [(arm, flags, s) for s in (0, 1, 2, 3)
                    for arm, flags in (("pairlab_flowoff", ["--pair-lab", "--flow-T", "0"]),
                                       ("pairlab_flowon", ["--pair-lab"]))]
    assert budget == 2.6
    assert repr(B.FLOW_PROBE_RULE) in text and "the flow pays" in text
    assert "carries the gain" not in text
    refs = B._probe_references_all()
    for pool in ("pairlab", "control"):
        for auc, _ in refs[pool]:
            assert repr(auc) in text
    meta = json.loads((nb_dir / "kernel-metadata-probe-queue-flowoff-pairlab.json").read_text())
    assert meta["id"] == "nsanya/so3c-probe-queue-flowoff-pairlab"


def test_k64_width_confirmation_and_its_finish(nb_dir) -> None:
    """Window 2026-10-31: the K=64 confirmation of width is the committed
    two-card pairlab60 command plus exactly the committed w64s24 width flags,
    and its finish kernel resumes it with the same command, mounting the first
    kernel's output."""
    import json
    pairlab60 = _assigned_list(ROOT / "notebooks" / "kaggle_k64_pairlab60_seeds01.ipynb", "BASE")
    long_base = _assigned_list(ROOT / "notebooks" / "kaggle_long_seeds_base_s0.ipynb", "BASE")
    width = _assigned_list(ROOT / "notebooks" / "kaggle_long_seeds_w64s24_s0.ipynb", "BASE")[len(long_base):]
    assert B.main(["--only", "k64_w64s24lab60_seeds01", "k64_w64s24lab60_finish_seeds01"]) == 0
    run = nb_dir / "kaggle_k64_w64s24lab60_seeds01.ipynb"
    fin = nb_dir / "kaggle_k64_w64s24lab60_finish_seeds01.ipynb"
    assert _assigned_list(run, "BASE") == pairlab60 + width
    assert _assigned_list(fin, "BASE") == _assigned_list(run, "BASE")
    for nb in (run, fin):
        text = "".join("".join(c["source"]) for c in json.loads(nb.read_text(encoding="utf-8"))["cells"])
        cap = 39000 if nb is run else B.K64_FINISH_MAX_SECONDS.get("w64s24lab60", 39000)
        assert "TAG, SEEDS, EPOCHS, MAX_SECONDS = 'w64s24lab60', [0, 1], 60, %d" % cap in text
        assert "--pair-lab-fp64" not in text
    meta = json.loads((nb_dir / "kernel-metadata-k64-w64s24lab60-finish-seeds01.json").read_text())
    assert meta["kernel_sources"] == ["nsanya/so3c-data-prep-k-128", "nsanya/so3c-k64-w64s24lab60-seeds01"]


def test_k64_seed2_kernel_pairs_the_pair_latent_with_its_reference(nb_dir) -> None:
    """Window 2026-10-31: the third K=64 pair-latent seed and its reference
    seed run in one two-card kernel, each the committed pairlab60 command plus
    exactly its flags and --pair-lab-fp64; the finish kernel mounts the first
    and reads the three-seed result by K64_CONFIRM_RULE."""
    import json
    pairlab60 = _assigned_list(ROOT / "notebooks" / "kaggle_k64_pairlab60_seeds01.ipynb", "BASE")
    assert B.main(["--only", "k64_seed2fp64", "k64_seed2fp64_finish"]) == 0
    for stem in ("k64_seed2fp64", "k64_seed2fp64_finish"):
        nb = nb_dir / ("kaggle_%s.ipynb" % stem)
        base = _assigned_list(nb, "BASE")
        jobs = {tag: (flags, s) for tag, flags, s in B.K64_SEED2_JOBS}
        assert base + jobs["pairlab60fp64"][0] == pairlab60 + ["--pair-lab-fp64"]
        assert base + jobs["pairlatlab60fp64"][0] == pairlab60 + ["--pair-latent", "8", "--pair-lab-fp64"]
        assert {s for _, s in jobs.values()} == {2}
        text = "".join("".join(c["source"]) for c in json.loads(nb.read_text(encoding="utf-8"))["cells"])
        assert "REFS, RULE = " in text and repr(B.K64_CONFIRM_RULE) in text
        assert 'WANT = "2.11.0+cu128"' in text and "CUDA_VISIBLE_DEVICES" in text
    meta = json.loads((nb_dir / "kernel-metadata-k64-seed2fp64-finish.json").read_text())
    assert meta["kernel_sources"] == ["nsanya/so3c-data-prep-k-128", "nsanya/so3c-k64-seed2fp64"]
    assert json.loads((nb_dir / "kernel-metadata-k64-seed2fp64.json").read_text())["id"] == "nsanya/so3c-k64-seed2fp64"


def test_k64_finish_queue_resumes_both_first_kernels(nb_dir) -> None:
    """Window 2026-10-31: one finish kernel resumes the width runs and the
    pair latent's seed 2 from both first kernels' mounted outputs, in priority
    order, each with exactly its first kernel's command; it reads the seed-2
    reference from the mount and prints both readings by K64_CONFIRM_RULE."""
    import json
    width_run = _assigned_list(ROOT / "notebooks" / "kaggle_k64_w64s24lab60_seeds01.ipynb", "BASE")
    seed2 = _assigned_list(ROOT / "notebooks" / "kaggle_k64_seed2fp64.ipynb", "BASE")
    seed2_jobs = {tag: flags for tag, flags, _ in B.K64_SEED2_JOBS}
    assert B.main(["--only", "k64_finish1031"]) == 0
    nb = nb_dir / "kaggle_k64_finish1031.ipynb"
    base = _assigned_list(nb, "BASE")
    assert base == seed2
    jobs = B.K64_FINISH_QUEUE_JOBS
    assert [(t, s) for t, _, s in jobs] == [("pairlatlab60fp64", 2), ("w64s24lab60", 0),
                                            ("w64s24lab60", 1), ("pairlab60fp64", 2)]
    for tag, flags, s in jobs:
        if tag == "w64s24lab60":
            assert base + flags == width_run
        else:
            assert flags == seed2_jobs[tag]
    text = "".join("".join(c["source"]) for c in json.loads(nb.read_text(encoding="utf-8"))["cells"])
    assert "READINGS, RULE = " in text and repr(B.K64_CONFIRM_RULE) in text
    assert '"--resume", "--max-seconds", str(left)' in text
    meta = json.loads((nb_dir / "kernel-metadata-k64-finish1031.json").read_text())
    assert meta["kernel_sources"] == ["nsanya/so3c-data-prep-k-128", "nsanya/so3c-k64-seed2fp64",
                                      "nsanya/so3c-k64-w64s24lab60-seeds01"]


def test_k64_combined_model_and_its_three_sessions(nb_dir) -> None:
    """Window 2026-11-07: the combined model (pair latent + width + float64
    pair features on top of --pair-lab) is the committed two-card pairlab60
    command plus exactly those flags; 60 epochs take three sessions, and each
    finish kernel mounts only the previous kernel and reads against width."""
    import json
    pairlab60 = _assigned_list(ROOT / "notebooks" / "kaggle_k64_pairlab60_seeds01.ipynb", "BASE")
    extra = ["--pair-latent", "8", "--act-hidden", "64", "--msg-dim", "24", "--scalar-dim", "24", "--pair-lab-fp64"]
    stems = ["k64_pairlatw64lab60fp64_seeds01", "k64_pairlatw64lab60fp64_finish_seeds01",
             "k64_pairlatw64lab60fp64_finish3_seeds01"]
    assert B.main(["--only"] + stems) == 0
    for stem in stems:
        nb = nb_dir / ("kaggle_%s.ipynb" % stem)
        assert _assigned_list(nb, "BASE") == pairlab60 + extra, stem
        text = "".join("".join(c["source"]) for c in json.loads(nb.read_text(encoding="utf-8"))["cells"])
        cap = 39000 if stem.endswith("fp64_seeds01") else B.K64_FINISH_MAX_SECONDS["pairlatw64lab60fp64"]
        assert "TAG, SEEDS, EPOCHS, MAX_SECONDS = 'pairlatw64lab60fp64', [0, 1], 60, %d" % cap in text
        if "finish" in stem:
            assert "'w64s24lab60'" in text and "RULE_REF" in text
            for row in B._k64_references(extra=("w64s24lab60",))["w64s24lab60"]:
                assert repr(row["auc"]) in text
    first = "nsanya/so3c-k64-pairlatw64lab60fp64-seeds01"
    m2 = json.loads((nb_dir / "kernel-metadata-k64-pairlatw64lab60fp64-finish-seeds01.json").read_text())
    m3 = json.loads((nb_dir / "kernel-metadata-k64-pairlatw64lab60fp64-finish3-seeds01.json").read_text())
    assert m2["kernel_sources"] == ["nsanya/so3c-data-prep-k-128", first]
    assert m3["id"] == "nsanya/so3c-k64-pairlatw64lab60fp64-finish3-seeds01"
    assert m3["kernel_sources"] == ["nsanya/so3c-data-prep-k-128", m2["id"]]

def test_combined_flow_off_has_two_sessions_and_mirrored_reading(nb_dir) -> None:
    """2026-11-29: the protocol-disagreement arbiter is the exact combined
    model plus --flow-T 0, with its finish kernel reading on minus off."""
    import json
    combined = _assigned_list(ROOT / "notebooks" / "kaggle_k64_pairlatw64lab60fp64_seeds01.ipynb", "BASE")
    tag = "pairlatw64lab60fp64flowoff"
    stems = ["k64_%s_seeds01" % tag, "k64_%s_finish_seeds01" % tag]
    assert B.main(["--only"] + stems) == 0
    for stem in stems:
        nb = nb_dir / ("kaggle_%s.ipynb" % stem)
        assert _assigned_list(nb, "BASE") == combined + ["--flow-T", "0"], stem
        text = "".join("".join(c["source"]) for c in
                       json.loads(nb.read_text(encoding="utf-8"))["cells"])
        cap = 39000 if stem == stems[0] else B.K64_FINISH_MAX_SECONDS[tag]
        assert "TAG, SEEDS, EPOCHS, MAX_SECONDS = '%s', [0, 1], 60, %d" % (tag, cap) in text
        assert repr(B.FLOW_OFF_RULE) in text and repr(B._k64_pooled_sd_all()) in text
        assert "the flow pays" in text and "the flow adds nothing" in text
        for row in B._k64_references(extra=("pairlatw64lab60fp64",))["pairlatw64lab60fp64"]:
            assert repr(row["auc"]) in text
    finish_nb = nb_dir / ("kaggle_%s.ipynb" % stems[1])
    finish_text = "".join("".join(c["source"]) for c in
                          json.loads(finish_nb.read_text(encoding="utf-8"))["cells"])
    assert "CONFIRMED at K=64" not in finish_text
    assert 'globals().get("DONE"' in finish_text
    assert B.K64_FINISH_PARTS.get(tag, 2) == 2
    first = "nsanya/so3c-k64-pairlatw64lab60fp64flowoff-seeds01"
    meta = json.loads((nb_dir / "kernel-metadata-k64-pairlatw64lab60fp64flowoff-finish-seeds01.json").read_text())
    assert meta["kernel_sources"] == ["nsanya/so3c-data-prep-k-128", first]


def test_pinned_setup_pins_the_local_torch_build() -> None:
    """2026-11-07: Kaggle's image moved to torch 2.11.0+cu130, and pip's
    "torch==2.11.0" is satisfied by it, so the pinned setup must ask for the
    exact local build, the one every reference run used."""
    assert 'WANT = "2.11.0+cu128"' in B.GPU_SETUP_T4_PINNED
    assert '"torch==" + WANT' in B.GPU_SETUP_T4_PINNED
    assert '"torch==2.11.0",' not in B.GPU_SETUP_T4_PINNED
