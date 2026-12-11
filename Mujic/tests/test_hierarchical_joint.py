from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mujic.checkpoint import (
    CheckpointLoadError,
    LOADER_VERSION,
    attach_meta,
    build_meta,
    config_hash,
    load_weights_into_model,
    strip_known_prefix,
    validate_meta,
)
from mujic.constants import ARCH_VERSION, LABEL_ORDER
from mujic.decode import (
    patient_argmax_from_slice_probs,
    patient_macro_f1,
)
from mujic.eval_guards import (
    assert_no_final_bypass,
    h1_gate_pass,
)
from mujic.adapter import JointLeafClassifier
from mujic.heads import DirectFiveClassHead, HierarchicalJointHead
from mujic.patient_metrics import patient_select_metrics
from mujic.losses import (
    empty_positive_keep_graph,
    factorized_per_sample,
    h1_loss,
    leaf_nll_per_sample,
    positive_ce_mean_full_batch,
)
from mujic.pcgrad import project_aux_onto_main


class TestLeafNormalization(unittest.TestCase):
    def test_five_class_leaf_sums_to_one(self):
        torch.manual_seed(0)
        head = HierarchicalJointHead(feature_dim=16, hidden_dim=16)
        out = head(torch.randn(32, 16))
        self.assertTrue(torch.allclose(out["p_leaf"].sum(-1), torch.ones(32), atol=1e-5))
        self.assertEqual(tuple(out["log_p_leaf"].shape), (32, 5))
        assert_no_final_bypass(head, out)

    def test_no_final_classifier_attribute(self):
        head = HierarchicalJointHead(8, 8)
        self.assertFalse(hasattr(head, "final_classifier"))


class TestLabelMapping(unittest.TestCase):
    def test_positive_index_is_target_minus_one(self):
        y = torch.tensor([0, 1, 2, 3, 4])
        self.assertEqual(LABEL_ORDER[0], "negative")
        self.assertEqual(list((y[y > 0] - 1).tolist()), [0, 1, 2, 3])


class TestIdentityNLL(unittest.TestCase):
    def test_leaf_nll_equals_root_bce_plus_masked_ce_mean(self):
        torch.manual_seed(1)
        head = HierarchicalJointHead(12, 12)
        h = torch.randn(64, 12)
        y = torch.tensor([0, 1, 2, 3, 4] * 12 + [0, 0, 1, 2])
        out = head(h)
        leaf = leaf_nll_per_sample(out["log_p_leaf"], y)
        fact = factorized_per_sample(out["root_logit"], out["positive_logits"], y)
        self.assertTrue(torch.allclose(leaf, fact, atol=1e-5))
        self.assertTrue(torch.allclose(leaf.mean(), fact.mean(), atol=1e-5))
        # Wrong reduction (mean over positives only) must NOT match
        mask = y > 0
        ce_pos = F.cross_entropy(out["positive_logits"][mask], y[mask] - 1, reduction="mean")
        bce = F.binary_cross_entropy_with_logits(
            out["root_logit"], (y > 0).float(), reduction="mean"
        )
        self.assertFalse(torch.allclose(leaf.mean(), bce + ce_pos, atol=1e-4))


class TestEmptyPositiveBatch(unittest.TestCase):
    def test_keep_graph_zero_connects_positive_head(self):
        torch.manual_seed(2)
        head = HierarchicalJointHead(10, 10)
        h = torch.randn(7, 10, requires_grad=True)
        y = torch.zeros(7, dtype=torch.long)
        out = head(h)
        loss = h1_loss(out["log_p_leaf"], y) + empty_positive_keep_graph(out["positive_logits"])
        loss.backward()
        for p in head.positive_joint_head.parameters():
            self.assertIsNotNone(p.grad)
            self.assertTrue(torch.allclose(p.grad, torch.zeros_like(p.grad), atol=1e-8))
        self.assertIsNotNone(head.root_head[-1].weight.grad)

    def test_positive_ce_full_batch_all_negative(self):
        logits = torch.randn(5, 4, requires_grad=True)
        y = torch.zeros(5, dtype=torch.long)
        loss = positive_ce_mean_full_batch(logits, y)
        loss.backward()
        self.assertIsNotNone(logits.grad)
        self.assertTrue(torch.allclose(logits.grad, torch.zeros_like(logits.grad)))


class TestPatientPool(unittest.TestCase):
    def test_arithmetic_mean_not_log_mean_exp(self):
        # two slices of patient A
        p = torch.tensor(
            [
                [0.70, 0.10, 0.10, 0.05, 0.05],
                [0.10, 0.70, 0.10, 0.05, 0.05],
                [1.00, 0.00, 0.00, 0.00, 0.00],
            ]
        )
        pids = ["A", "A", "B"]
        ids, pooled, pred = patient_argmax_from_slice_probs(p, pids)
        self.assertEqual(ids, ["A", "B"])
        mean_a = p[:2].mean(0)
        self.assertTrue(torch.allclose(pooled[0], mean_a, atol=1e-6))
        self.assertEqual(int(pred[0]), int(mean_a.argmax()))
        # Geometric mean of slice probs (mean in log space) is not the test rule
        geo = (p[:2].clamp(min=1e-12).log().mean(0)).exp()
        geo = geo / geo.sum()
        self.assertFalse(torch.allclose(pooled[0], geo, atol=1e-4))

    def test_patient_macro_f1_balanced(self):
        y = [0, 1, 2, 3, 4]
        self.assertAlmostEqual(patient_macro_f1(y, y), 1.0)


class TestPCGrad(unittest.TestCase):
    def test_projects_only_when_dot_negative(self):
        main = [torch.tensor([1.0, 0.0])]
        aux_neg = [torch.tensor([-1.0, 1.0])]
        proj = project_aux_onto_main(main, aux_neg)
        self.assertTrue(torch.allclose(proj[0], torch.tensor([0.0, 1.0]), atol=1e-5))
        aux_pos = [torch.tensor([1.0, 1.0])]
        keep = project_aux_onto_main(main, aux_pos)
        self.assertTrue(torch.allclose(keep[0], aux_pos[0]))


class TestCheckpointMeta(unittest.TestCase):
    def test_reject_legacy_without_meta(self):
        with self.assertRaises(ValueError):
            validate_meta({"model": {}})

    def test_hash_and_label_order(self):
        cfg = {"run_name": "H1_hierarchical_leaf_nll", "enable_main_protected_pcgrad": False}
        meta = build_meta(
            run_name="H1_hierarchical_leaf_nll",
            kind="h1",
            config=cfg,
            n_patients_by_class={0: 10, 1: 4},
        )
        self.assertEqual(meta["arch_version"], ARCH_VERSION)
        self.assertEqual(meta["head_type"], "hierarchical_joint")
        self.assertEqual(meta["label_order"], list(LABEL_ORDER))
        packed = attach_meta({"state_dict": {}}, meta)
        got = validate_meta(
            packed,
            expected_kind="h1",
            expected_config_hash=config_hash(cfg),
        )
        self.assertEqual(got["selection_metric"], "patient_macro_f1")
        self.assertEqual(got["head_type"], "hierarchical_joint")
        with self.assertRaises(ValueError):
            validate_meta(packed, expected_kind="h1", expected_config_hash="deadbeef")

    def test_b0_meta_uses_direct_arch(self):
        meta = build_meta(
            run_name="B0_direct_5class",
            kind="b0",
            config={"joint_leaf": "b0"},
            n_patients_by_class={0: 1},
        )
        self.assertEqual(meta["arch_version"], "direct_5class_v1")
        self.assertEqual(meta["head_type"], "direct_5class")
        packed = attach_meta({"state_dict": {}}, meta)
        got = validate_meta(packed, expected_kind="b0")
        self.assertEqual(got["head_type"], "direct_5class")


class TestH1Gate(unittest.TestCase):
    def test_gate_threshold(self):
        self.assertTrue(h1_gate_pass(0.80, 0.81, min_delta=-0.02))
        self.assertFalse(h1_gate_pass(0.70, 0.81, min_delta=-0.02))

    def test_engineering_vs_superiority(self):
        from mujic.phase2_protocol_checks import (
            engineering_tolerance_gate,
            statistical_noninferiority_gate,
            statistical_superiority_gate,
            assert_no_superiority_claim_language,
        )

        eng = engineering_tolerance_gate(0.9188, 0.9446)
        self.assertEqual(eng.name, "engineering_tolerance_gate")
        self.assertFalse(eng.passed)  # -0.0258 < -0.02
        self.assertIn("NOT_statistical_noninferiority", eng.detail)
        eng2 = engineering_tolerance_gate(0.93, 0.9446)
        self.assertTrue(eng2.passed)
        self.assertFalse(statistical_noninferiority_gate([-0.10, 0.01]).passed)
        self.assertTrue(statistical_noninferiority_gate([-0.01, 0.02]).passed)
        self.assertFalse(statistical_superiority_gate([-0.01, 0.02]).passed)
        self.assertTrue(statistical_superiority_gate([0.01, 0.05]).passed)
        with self.assertRaises(AssertionError):
            assert_no_superiority_claim_language("模型显著提升性能", superiority_passed=False)


class TestB0Head(unittest.TestCase):
    def test_b0_probs(self):
        head = DirectFiveClassHead(8, 8)
        out = head(torch.randn(4, 8))
        self.assertTrue(torch.allclose(out["p_leaf"].sum(-1), torch.ones(4), atol=1e-5))


class TestAdapter(unittest.TestCase):
    def test_h1_loss_and_no_final(self):
        clf = JointLeafClassifier(input_dim=16, hidden_dim=32, kind="h1")
        self.assertFalse(hasattr(clf, "final_classifier"))
        y = torch.tensor([0, 1, 2, 3, 4, 0])
        logits = clf(torch.randn(6, 16))
        self.assertEqual(tuple(logits.shape), (6, 5))
        loss, details = clf.compute_hierarchical_loss(y)
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(details["loss_mode"], "h1_leaf_nll")
        self.assertTrue(torch.equal(logits.argmax(-1), clf._last_hierarchical_outputs["pred"]))

    def test_patient_select_overrides_slice_majority(self):
        # two slices patient A disagree; mean should pick class 0
        probs = np.array(
            [
                [0.6, 0.4, 0, 0, 0],
                [0.55, 0.45, 0, 0, 0],
                [0.1, 0.9, 0, 0, 0],
            ],
            dtype=np.float64,
        )
        labels = np.array([0, 0, 1])
        m = patient_select_metrics(probs, labels, ["A", "A", "B"])
        self.assertEqual(m["n_patients"], 2.0)
        self.assertGreater(m["macro_f1"], 0.0)


class TestTrainLink(unittest.TestCase):
    def test_head_params_enter_optimizer_and_first_step_updates(self):
        from mujic.train_diag import (
            assert_classifier_params_in_optimizer,
            build_joint_param_groups,
            head_parameters,
            verify_first_step,
        )

        class Wrap(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.classifier = JointLeafClassifier(8, 16, kind="b0")
                self.fusion = torch.nn.Linear(8, 8)

        model = Wrap()
        y = torch.tensor([0, 1, 2, 3])
        x = torch.randn(4, 8)
        logits = model.classifier(x)
        loss, details = model.classifier.compute_hierarchical_loss(y)
        self.assertEqual(details["loss_mode"], "b0_ce_logits")
        self.assertTrue(torch.allclose(loss, F.cross_entropy(logits, y), atol=1e-5))
        looks_like_log_prob = bool(torch.all(logits <= 0)) and torch.allclose(
            logits.exp().sum(-1), torch.ones(logits.size(0)), atol=1e-3
        )
        self.assertFalse(looks_like_log_prob)
        groups, _ = build_joint_param_groups(model)
        opt = torch.optim.SGD(groups, lr=1e-3)
        assert_classifier_params_in_optimizer(model, opt)
        params = head_parameters(model)
        before = [p.detach().clone() for p in params]
        loss.backward()
        opt.step()
        stats = verify_first_step(params, before, opt)
        self.assertGreater(stats["max_abs_delta"], 0.0)
        self.assertEqual(stats["lr"], 1e-3)

    def test_b0_rejects_log_probabilities(self):
        log_p = F.log_softmax(torch.randn(3, 5), dim=-1)
        with self.assertRaises(RuntimeError):
            JointLeafClassifier._reject_log_prob_logits(log_p)

    def test_joint_eval_source_has_no_legacy_field(self):
        import inspect

        from mujic.eval_joint import run_joint_eval

        src = inspect.getsource(run_joint_eval)
        self.assertNotIn("final_without_level_probs", src)

    def test_global_aggregate_94_patients(self):
        from mujic.train_diag import dedupe_and_patient_f1

        # 4 shards, overlapping sample ids, 94 unique patients
        sids, pids, labels, rows = [], [], [], []
        for rank in range(4):
            for i in range(30):
                sid = rank * 25 + i  # overlap of 5 ids between neighbors
                sids.append(sid)
                pids.append(f"p{sid % 94}")
                labels.append(sid % 5)
                rows.append([0.2] * 5)
        # force exactly the ids 0..93 plus duplicates
        sids, pids, labels, rows = [], [], [], []
        for sid in list(range(94)) + list(range(20)):
            sids.append(sid)
            pids.append(f"p{sid % 94}")
            labels.append(sid % 5)
            prob = [0.0] * 5
            prob[sid % 5] = 1.0
            rows.append(prob)
        m = dedupe_and_patient_f1(sids, pids, labels, rows, expected_patients=94)
        self.assertEqual(m["n_patients"], 94.0)
        with self.assertRaises(AssertionError):
            dedupe_and_patient_f1(sids, pids, labels, rows, expected_patients=93)

    def test_all_gather_rows_yields_94_patients(self):
        import torch.distributed as dist

        from mujic.train_diag import all_gather_rows

        shards = []
        for rank in range(4):
            start = rank * 24
            ids = list(range(start, start + 24))
            if rank == 3:
                ids = list(range(72, 94))
            shards.append(
                {
                    "sample_ids": ids,
                    "patient_ids": [f"p{i}" for i in ids],
                    "labels": [i % 5 for i in ids],
                    "probs": torch.eye(5)[[i % 5 for i in ids]],
                }
            )

        def fake_gather(bucket, payload):
            del payload
            for i, shard in enumerate(shards):
                bucket[i] = shard

        orig_avail = dist.is_available
        orig_init = dist.is_initialized
        orig_world = dist.get_world_size
        orig_gather = dist.all_gather_object
        dist.is_available = lambda: True
        dist.is_initialized = lambda: True
        dist.get_world_size = lambda: 4
        dist.all_gather_object = fake_gather
        try:
            gathered = all_gather_rows([], [], [], torch.zeros(0, 5))
        finally:
            dist.is_available = orig_avail
            dist.is_initialized = orig_init
            dist.get_world_size = orig_world
            dist.all_gather_object = orig_gather
        from mujic.train_diag import dedupe_and_patient_f1

        m = dedupe_and_patient_f1(
            gathered["sample_ids"],
            gathered["patient_ids"],
            gathered["labels"],
            gathered["probs"],
            expected_patients=94,
        )
        self.assertEqual(m["n_patients"], 94.0)

    def test_lower_loss_does_not_replace_best(self):
        from mujic.train_diag import should_replace_best

        self.assertFalse(should_replace_best(0.08, 0.097, 1.2, 1.8))
        self.assertTrue(should_replace_best(0.20, 0.097, 1.9, 1.2))

    def test_ddp_val_loss_uses_global_sum_over_count(self):
        """Four-rank simulation must match single-card mean; averaging local means is forbidden."""
        from mujic.train_diag import (
            reduce_mean_loss,
            simulate_ddp_mean_loss,
        )

        # Uneven shard sizes / local means — classic bug case
        rank_sums = [10.0, 20.0, 6.0, 4.0]  # loss*n
        rank_counts = [5.0, 5.0, 2.0, 8.0]
        local_means = [s / c for s, c in zip(rank_sums, rank_counts)]
        wrong = float(sum(local_means) / len(local_means))
        correct = simulate_ddp_mean_loss(rank_sums, rank_counts)
        self.assertAlmostEqual(correct, sum(rank_sums) / sum(rank_counts), places=8)
        self.assertNotAlmostEqual(wrong, correct, places=4)

        # Single-card path (no dist): reduce_mean_loss(total_sum, total_n)
        single = reduce_mean_loss(sum(rank_sums), sum(rank_counts))
        self.assertAlmostEqual(single, correct, places=8)

        # Simulate 4-rank all_reduce by summing then dividing
        simulated_global = reduce_mean_loss(sum(rank_sums), sum(rank_counts))
        self.assertAlmostEqual(simulated_global, single, places=8)

    def test_metric_field_names_explicit(self):
        from mujic.diag_metrics import root_metrics
        import numpy as np

        y = np.array([0, 1, 2, 0, 3])
        root = np.array([-1.0, 2.0, 1.0, -0.5, 0.1])
        r = root_metrics(y, root)
        self.assertIn("balanced_accuracy", r)
        self.assertIn("pred_positive_rate", r)


class TestEvaluateJointLeaf(unittest.TestCase):
    def test_b0_prediction_is_softmax_logits_not_labels(self):
        import inspect

        from mujic.evaluate_joint_leaf import extract_joint_probs
        from mujic.heads import DirectFiveClassHead

        src = inspect.getsource(extract_joint_probs)
        self.assertIn("softmax", src)
        # Prediction path must not read a labels tensor variable
        self.assertNotRegex(src, r"\blabels\s*[=,\)]")
        head = DirectFiveClassHead(8, 8)
        h = torch.randn(4, 8)
        packed = head(h)
        labels = torch.tensor([0, 1, 2, 3])  # must not affect preds
        p1, pred1, _ = extract_joint_probs("b0", returned_logits=packed["logits"], packed=packed)
        # mutate labels-looking fields if somehow present — still same
        p2, pred2, _ = extract_joint_probs("b0", returned_logits=packed["logits"], packed=packed)
        self.assertTrue(torch.equal(pred1, pred2))
        self.assertTrue(torch.allclose(p1, F.softmax(packed["logits"], dim=-1), atol=1e-6))
        del labels

    def test_h1_prediction_is_p_leaf_not_target_minus_one(self):
        import inspect

        from mujic.evaluate_joint_leaf import (
            assert_prediction_source_contract,
            extract_joint_probs,
        )
        from mujic.heads import HierarchicalJointHead

        src = inspect.getsource(extract_joint_probs)
        self.assertNotIn("target", src)
        self.assertNotIn("y - 1", src)
        self.assertNotIn("y-1", src)
        head = HierarchicalJointHead(12, 12)
        packed = head(torch.randn(5, 12))
        assert_prediction_source_contract("h1", packed)
        p, pred, extras = extract_joint_probs("h1", returned_logits=packed["log_p_leaf"], packed=packed)
        self.assertTrue(torch.equal(pred, packed["p_leaf"].argmax(-1)))
        self.assertTrue(torch.allclose(p, packed["p_leaf"], atol=1e-6))
        with self.assertRaises(AssertionError):
            bad = dict(packed)
            bad["target_minus_one"] = torch.zeros(5)
            assert_prediction_source_contract("h1", bad)

    def test_dedupe_rejects_conflicting_probs(self):
        from mujic.evaluate_joint_leaf import dedupe_by_sample_id
        import numpy as np

        probs = np.array(
            [
                [0.2, 0.2, 0.2, 0.2, 0.2],
                [0.9, 0.025, 0.025, 0.025, 0.025],  # same sample_id, different probs
                [0.2, 0.2, 0.2, 0.2, 0.2],
            ]
        )
        with self.assertRaises(AssertionError):
            dedupe_by_sample_id(
                [1, 1, 2],
                ["a", "a", "b"],
                [0, 0, 1],
                probs,
            )
        # identical duplicates OK
        ok = dedupe_by_sample_id(
            [1, 1, 2],
            ["a", "a", "b"],
            [0, 0, 1],
            np.array([[0.2] * 5, [0.2] * 5, [1, 0, 0, 0, 0]], dtype=np.float64),
        )
        self.assertEqual(ok["n_dropped_duplicates"], 1)
        self.assertEqual(len(ok["sample_ids"]), 2)


class TestPathologyPolicy(unittest.TestCase):
    def test_missing_is_zeros_never_randn(self):
        from mujic.pathology_policy import (
            missing_pathology_tensor,
        )
        import inspect

        src = inspect.getsource(missing_pathology_tensor)
        self.assertNotIn("torch.randn", src)
        self.assertNotIn("np.random", src)
        t = missing_pathology_tensor()
        self.assertTrue(torch.equal(t, torch.zeros_like(t)))

    def test_eval_returns_all_filenames_for_mean_pool(self):
        from mujic.pathology_policy import (
            mean_pool_features,
            select_pathology_filenames,
        )

        names = select_pathology_filenames(["b.jpg", "a.jpg", "c.jpg"], is_train=False)
        self.assertEqual(set(names), {"b.jpg", "a.jpg", "c.jpg"})
        feats = [torch.ones(4) * i for i in (1.0, 3.0, 5.0)]
        pooled = mean_pool_features(feats)
        self.assertTrue(torch.allclose(pooled, torch.ones(4) * 3.0))

    def test_mask_zeros_features(self):
        from mujic.pathology_policy import (
            pathology_batch_policy,
        )

        feats = torch.randn(3, 8)
        mask = torch.tensor([True, False, True])
        out, m = pathology_batch_policy(mask, feats)
        self.assertTrue(torch.equal(out[1], torch.zeros(8)))
        self.assertTrue(torch.allclose(out[0], feats[0]))

    def test_single_slide_encode(self):
        from mujic.pathology_policy import (
            encode_pathology_batch,
        )

        def enc(x):
            # x: [B,3,H,W] → sum over spatial as toy feature
            return x.mean(dim=(2, 3)).mean(dim=1, keepdim=True).expand(-1, 4) + 1.0

        img = torch.ones(2, 3, 8, 8)
        feats = encode_pathology_batch(enc, img, has_pathology=torch.tensor([True, True]))
        self.assertEqual(tuple(feats.shape), (2, 4))
        self.assertTrue(torch.allclose(feats, torch.ones(2, 4) * 2.0))

    def test_multi_slide_mean_pool(self):
        from mujic.pathology_policy import (
            encode_pathology_batch,
        )

        def enc(x):
            # feature = mean intensity → [B, 5]
            v = x.reshape(x.shape[0], -1).mean(dim=1, keepdim=True)
            return v.expand(-1, 5)

        # B=1, N=3 slides with intensities 1,3,5 → mean feature 3
        slides = torch.stack(
            [torch.ones(3, 4, 4) * 1.0, torch.ones(3, 4, 4) * 3.0, torch.ones(3, 4, 4) * 5.0],
            dim=0,
        ).unsqueeze(0)
        feats = encode_pathology_batch(
            enc, slides, has_pathology=torch.tensor([True]), n_slides=torch.tensor([3])
        )
        self.assertTrue(torch.allclose(feats, torch.ones(1, 5) * 3.0))

    def test_missing_zeros_feature_after_encode(self):
        from mujic.pathology_policy import (
            encode_pathology_batch,
        )

        def enc(x):
            return torch.ones(x.shape[0], 7) * 9.0

        img = torch.zeros(2, 3, 4, 4)
        feats = encode_pathology_batch(
            enc, img, has_pathology=torch.tensor([True, False])
        )
        self.assertTrue(torch.allclose(feats[0], torch.ones(7) * 9.0))
        self.assertTrue(torch.equal(feats[1], torch.zeros(7)))

    def test_multi_slide_order_invariance(self):
        from mujic.pathology_policy import (
            encode_slides_mean_pool,
        )

        def enc(x):
            return x.mean(dim=(1, 2, 3))

        a = torch.ones(3, 4, 4) * 1.0
        b = torch.ones(3, 4, 4) * 2.0
        c = torch.ones(3, 4, 4) * 4.0
        f1 = encode_slides_mean_pool(enc, torch.stack([a, b, c], 0))
        f2 = encode_slides_mean_pool(enc, torch.stack([c, a, b], 0))
        f3 = encode_slides_mean_pool(enc, torch.stack([b, c, a], 0))
        self.assertTrue(torch.allclose(f1, f2))
        self.assertTrue(torch.allclose(f1, f3))

    def test_forbid_sorted_first_as_formal(self):
        from mujic.pathology_policy import (
            select_pathology_filenames,
            assert_formal_policy_forbids_sorted_first,
        )

        assert_formal_policy_forbids_sorted_first()
        with self.assertRaises(RuntimeError):
            select_pathology_filenames(["b.jpg", "a.jpg"], is_train=False, formal_eval=False)

    def test_warmup_lambda_leaves_lr_at_zero_until_stepped(self):
        p = torch.nn.Parameter(torch.zeros(1))
        opt = torch.optim.SGD([p], lr=2e-5)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda step: (step / 1000.0) if step < 1000 else 1.0)
        self.assertEqual(opt.param_groups[0]["lr"], 0.0)
        sched.step()
        self.assertGreater(opt.param_groups[0]["lr"], 0.0)

    def test_invalid_run_marker_blocks_load(self):
        import tempfile
        from pathlib import Path

        from mujic.checkpoint import (
            assert_checkpoint_not_invalid,
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sft = root / "sft"
            sft.mkdir()
            ckpt = sft / "best_model.pth"
            ckpt.write_bytes(b"x")
            (root / "INVALID_RUN_ZERO_LR.json").write_text('{"status":"INVALID"}', encoding="utf-8")
            with self.assertRaises(RuntimeError):
                assert_checkpoint_not_invalid(ckpt)


class TestPhase2ProtocolChecks(unittest.TestCase):
    def test_shared_lr_matrix_and_roles(self):
        from mujic.phase2_protocol_checks import (
            assert_shared_lr_matrix,
            assert_config_frozen_before_dev_validation_reeval,
            assert_test_set_untouched,
            phase2_status,
            DATA_ROLE_DEV_VALIDATION_94,
            PHASE2_SEEDS,
            CANONICAL_PROTOCOL,
            write_protocol_sha256,
            assert_canonical_protocol,
            REDIRECT_MARKER,
        )

        write_protocol_sha256()
        meta = assert_canonical_protocol()
        self.assertEqual(meta["status"], "DRAFT_NOT_EXECUTED")
        shared = {"head_lr": 3e-4, "feature_lr": 3e-5, "fusion_lr": 0.0}
        assert_shared_lr_matrix(shared, dict(shared))
        with self.assertRaises(AssertionError):
            assert_shared_lr_matrix(shared, {"head_lr": 1e-4, "feature_lr": 3e-5, "fusion_lr": 0.0})
        with self.assertRaises(RuntimeError):
            assert_config_frozen_before_dev_validation_reeval(
                config_frozen=False, allow_dev_validation_eval=True
            )
        with self.assertRaises(RuntimeError):
            assert_test_set_untouched(test_accessed=True, analysis_frozen=False)
        st = phase2_status()
        self.assertEqual(st["status"], "DRAFT_NOT_EXECUTED")
        self.assertEqual(st["seeds_reserved"], list(PHASE2_SEEDS))
        self.assertEqual(st["data_roles"]["dev_compare"], DATA_ROLE_DEV_VALIDATION_94)
        self.assertEqual(st["seed_selection"], "all_three_no_best_seed")
        self.assertEqual(st["primary_inference_object"], "three_seed_probability_ensemble")
        self.assertEqual(st["single_seed_mean_sd_role"], "stability_only")
        self.assertEqual(st["best_checkpoint_selection_split"], "internal_val")
        self.assertEqual(st["expected_runs"]["train_jobs_total"], 10)
        self.assertEqual(st["expected_runs"]["readonly_eval_jobs_total"], 2)
        self.assertEqual(st["expected_runs"]["jobs_total"], 12)
        text = CANONICAL_PROTOCOL.read_text(encoding="utf-8")
        self.assertIn("DRAFT_NOT_EXECUTED", text)
        self.assertIn("development validation set", text.lower())
        self.assertIn("engineering_tolerance_gate", text)
        self.assertIn("statistical_noninferiority", text)
        self.assertIn("statistical_superiority", text)
        self.assertIn("不再属于未接触的独立验证集", text)
        self.assertIn("development_validation_set_94", text)
        self.assertIn("10 次训练 + 2 次只读评估 = 12 个作业", text)
        self.assertNotIn("12 训练 + 2 评估", text)
        self.assertIn("三 seed 概率集成模型", text)
        self.assertIn("best checkpoint 必须只由 `internal_val`", text)
        self.assertNotIn("| 正式验证集 |", text)
        redirect = (
            ROOT
            / "mujic/gate_runs/post_reconcile_audit/phase2_protocol.md"
        )
        self.assertIn(REDIRECT_MARKER, redirect.read_text(encoding="utf-8"))

    def test_internal_split_patient_level_no_leak(self):
        from mujic.phase2_protocol_checks import (
            make_internal_development_split,
        )

        recs = []
        for pid, lab in enumerate([0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4]):
            recs.append({"patient_id": f"p{pid}", "label": lab})
            recs.append({"patient_id": f"p{pid}", "label": lab})  # two slices
        recs.append({"patient_id": "p0", "label": 0})
        out = make_internal_development_split(recs)
        train, val = set(out["train_fit_patient_ids"]), set(out["internal_val_patient_ids"])
        self.assertFalse(train & val)
        self.assertEqual(train | val, {f"p{i}" for i in range(20)})
        self.assertEqual(len(out["split_hash"]), 64)
        with self.assertRaises(AssertionError):
            make_internal_development_split(
                [{"patient_id": "x", "label": 0}, {"patient_id": "x", "label": 1}]
            )

    def test_select_shared_lr_mean_then_smaller(self):
        from mujic.phase2_protocol_checks import (
            select_shared_head_lr,
        )

        # 3e-4 better mean
        pick = select_shared_head_lr(
            {1e-4: {"b0": 0.80, "h1": 0.70}, 3e-4: {"b0": 0.82, "h1": 0.78}}
        )
        self.assertAlmostEqual(pick["head_lr"], 3e-4)
        # tie mean → smaller lr
        pick2 = select_shared_head_lr(
            {1e-4: {"b0": 0.80, "h1": 0.80}, 3e-4: {"b0": 0.90, "h1": 0.70}}
        )
        self.assertAlmostEqual(pick2["head_lr"], 1e-4)
        self.assertAlmostEqual(pick2["score"], 0.80)

    def test_paired_bootstrap_same_index_and_fixed_labels(self):
        from mujic.phase2_protocol_checks import (
            paired_bootstrap_delta_macro_f1,
            average_seed_patient_probs,
        )

        y = np.array([0, 1, 2, 3, 4, 0, 1, 2])
        pb = np.eye(5)[[0, 1, 2, 3, 4, 0, 1, 2]]
        ph = pb.copy()
        ph[0] = np.array([0, 1, 0, 0, 0])  # one discordant
        out = paired_bootstrap_delta_macro_f1(y, probs_b0=pb, probs_h1=ph, n_boot=200)
        self.assertEqual(out["labels"], [0, 1, 2, 3, 4])
        self.assertEqual(out["ci_method"], "percentile")
        self.assertEqual(len(out["ci95"]), 2)
        self.assertIn("point_h1_minus_b0_macro_f1", out)
        # missing class in a tiny resample still uses 5-class denominator
        y2 = np.array([0, 0, 0, 1])
        p0 = np.array([[1, 0, 0, 0, 0]] * 4)
        p1 = p0.copy()
        tiny = paired_bootstrap_delta_macro_f1(y2, probs_b0=p0, probs_h1=p1, n_boot=50)
        self.assertEqual(tiny["labels"], [0, 1, 2, 3, 4])
        avg = average_seed_patient_probs([pb, pb, pb])
        self.assertTrue(np.allclose(avg, pb))


class _TinyWrap(torch.nn.Module):
    def __init__(self, inner: torch.nn.Module):
        super().__init__()
        self.module = inner


class TestCanonicalLoader(unittest.TestCase):
    def _toy_b0(self):
        return JointLeafClassifier(input_dim=8, hidden_dim=16, kind="b0")

    def _toy_h1(self):
        return JointLeafClassifier(input_dim=8, hidden_dim=16, kind="h1")

    def _meta(self, kind: str, **extra):
        meta = build_meta(
            run_name="B0_direct_5class" if kind == "b0" else "H1_hierarchical_leaf_nll",
            kind=kind,
            config={"joint_leaf": kind, "split_hash": extra.get("split_hash", "abc")},
            n_patients_by_class={0: 1},
        )
        meta.update(extra)
        return meta

    def test_ddp_checkpoint_loads_into_non_ddp(self):
        src = self._toy_b0()
        dst = self._toy_b0()
        prefixed = {f"module.{k}": v.detach().clone() for k, v in src.state_dict().items()}
        blob = attach_meta({"trainable_state_dict": prefixed, "trainable_only": True}, self._meta("b0"))
        report = load_weights_into_model(dst, blob, expected_kind="b0")
        self.assertEqual(report["coverage"]["head_tensor_ratio"], 1.0)
        for k, v in src.state_dict().items():
            if "classifier" in k or "leaf_head" in k or "feature_extractor" in k:
                self.assertTrue(torch.equal(dst.state_dict()[k], v))

    def test_non_ddp_checkpoint_loads_into_wrapped_model(self):
        src = self._toy_b0()
        dst = _TinyWrap(self._toy_b0())
        blob = attach_meta(
            {"trainable_state_dict": {k: v.detach().clone() for k, v in src.state_dict().items()}, "trainable_only": True},
            self._meta("b0"),
        )
        load_weights_into_model(dst, blob, expected_kind="b0")
        for k, v in src.state_dict().items():
            self.assertTrue(torch.equal(dst.module.state_dict()[k], v))

    def test_module_prefix_stripped_once_from_start(self):
        bare, prefix = strip_known_prefix("module.module.classifier.leaf_head.weight")
        self.assertEqual(prefix, "module.")
        self.assertEqual(bare, "module.classifier.leaf_head.weight")
        bare2, _ = strip_known_prefix("model.module.classifier.x")
        self.assertEqual(bare2, "classifier.x")

    def test_zero_matched_tensors_raises(self):
        dst = self._toy_b0()
        blob = attach_meta(
            {"trainable_state_dict": {"module.not_a_real_key": torch.zeros(2)}, "trainable_only": True},
            self._meta("b0"),
        )
        with self.assertRaises(CheckpointLoadError):
            load_weights_into_model(dst, blob, expected_kind="b0")

    def test_missing_head_tensor_raises(self):
        src = self._toy_b0()
        dst = self._toy_b0()
        sd = {k: v.detach().clone() for k, v in src.state_dict().items()}
        drop = next(k for k in sd if "leaf_head" in k)
        del sd[drop]
        blob = attach_meta({"trainable_state_dict": sd, "trainable_only": True}, self._meta("b0"))
        with self.assertRaises(CheckpointLoadError):
            load_weights_into_model(dst, blob, expected_kind="b0")

    def test_head_shape_mismatch_raises(self):
        src = self._toy_b0()
        dst = self._toy_b0()
        sd = {k: v.detach().clone() for k, v in src.state_dict().items()}
        key = next(k for k in sd if "leaf_head" in k)
        sd[key] = torch.zeros(3, 3)
        blob = attach_meta({"trainable_state_dict": sd, "trainable_only": True}, self._meta("b0"))
        with self.assertRaises(CheckpointLoadError):
            load_weights_into_model(dst, blob, expected_kind="b0")

    def test_b0_checkpoint_rejected_on_h1(self):
        src = self._toy_b0()
        dst = self._toy_h1()
        blob = attach_meta(
            {"trainable_state_dict": src.state_dict(), "trainable_only": True},
            self._meta("b0"),
        )
        with self.assertRaises((ValueError, CheckpointLoadError)):
            load_weights_into_model(dst, blob, expected_kind="h1")

    def test_h1_checkpoint_rejected_on_b0(self):
        src = self._toy_h1()
        dst = self._toy_b0()
        blob = attach_meta(
            {"trainable_state_dict": src.state_dict(), "trainable_only": True},
            self._meta("h1"),
        )
        with self.assertRaises((ValueError, CheckpointLoadError)):
            load_weights_into_model(dst, blob, expected_kind="b0")

    def test_label_config_split_hash_mismatch_rejected(self):
        src = self._toy_b0()
        dst = self._toy_b0()
        meta = self._meta("b0", split_hash="good_split")
        blob = attach_meta({"trainable_state_dict": src.state_dict(), "trainable_only": True}, meta)
        with self.assertRaises(ValueError):
            load_weights_into_model(dst, blob, expected_kind="b0", expected_label_order=("nope",))
        with self.assertRaises(ValueError):
            load_weights_into_model(dst, blob, expected_kind="b0", expected_config_hash="deadbeef")
        with self.assertRaises(ValueError):
            load_weights_into_model(
                dst, blob, expected_kind="b0", expected_split_hash="other", require_split_hash=True
            )

    def test_reference_output_matches_after_load(self):
        src = self._toy_b0()
        src.eval()
        x = torch.randn(3, 8)
        with torch.no_grad():
            ref = src(x).clone()
        dst = self._toy_b0()
        blob = attach_meta(
            {"trainable_state_dict": src.state_dict(), "trainable_only": True},
            self._meta("b0"),
        )
        load_weights_into_model(dst, blob, expected_kind="b0")
        dst.eval()
        with torch.no_grad():
            got = dst(x)
        self.assertTrue(torch.equal(ref, got))

    def test_silent_strict_false_forbidden(self):
        dst = self._toy_b0()
        blob = attach_meta(
            {"trainable_state_dict": self._toy_b0().state_dict(), "trainable_only": True},
            self._meta("b0"),
        )
        with self.assertRaises(CheckpointLoadError):
            load_weights_into_model(dst, blob, expected_kind="b0", silent_strict_false=True)
        src = Path(ROOT / "mujic/run_phase2_internal_lr.py").read_text()
        self.assertIn("load_joint_checkpoint", src)
        self.assertNotIn("strict=False", src.split("def evaluate_best_on_internal_val")[1].split("return {")[0])
        self.assertEqual(LOADER_VERSION, "canonical_safe_loader_v2")


class TestPhase2OfflineValLoaderContract(unittest.TestCase):
    """Offline evaluate_best must mirror train.py val construction (Normalize fork)."""

    def test_source_forbids_get_val_transforms_in_evaluate_best(self):
        src = Path(
            ROOT / "mujic/run_phase2_internal_lr.py"
        ).read_text(encoding="utf-8")
        block = src.split("def evaluate_best_on_internal_val")[1].split("\n\ndef ")[0]
        self.assertIn("build_phase2_internal_val_loader", block)
        self.assertNotIn("get_val_transforms", block)
        self.assertIn("distributed_gather=False", block)
        self.assertIn("num_workers=OFFLINE_NUM_WORKERS", block)
        self.assertIn("seed_phase2_model_init", block)

    def test_train_aligned_transforms_have_no_normalize(self):
        from mujic.run_phase2_internal_lr import (
            BATCH_SIZE,
            OFFLINE_NUM_WORKERS,
            PHASE2_MODEL_INIT_SEED,
            phase2_train_aligned_transforms,
        )
        from torchvision import transforms as T

        tf = phase2_train_aligned_transforms()
        types = [type(t) for t in tf.transforms]
        self.assertIn(T.Resize, types)
        self.assertIn(T.ToTensor, types)
        self.assertNotIn(T.Normalize, types)
        self.assertEqual(BATCH_SIZE, 4)
        self.assertEqual(OFFLINE_NUM_WORKERS, 0)
        self.assertEqual(PHASE2_MODEL_INIT_SEED, 42)

    def test_mock_rag_text_equals_none(self):
        from mujic.run_phase2_internal_lr import (
            phase2_mock_rag_retriever,
        )
        from dataset import MultimodalCancerDataset

        rag = phase2_mock_rag_retriever()
        self.assertIn("Mock", rag.__class__.__name__)
        # Dataset short-circuit: Mock* and None both yield the same knowledge string.
        class _Probe(MultimodalCancerDataset):
            def __init__(self, graph_rag):
                self.graph_rag = graph_rag

        self.assertEqual(
            _Probe(None)._get_rag_knowledge("p", "c", {}),
            _Probe(rag)._get_rag_knowledge("p", "c", {}),
        )


if __name__ == "__main__":
    unittest.main()
