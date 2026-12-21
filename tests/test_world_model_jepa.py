"""Tests for Cross-Modal Assay-Spectrum-Protocol JEPA World Model (`AssayJEPA`)."""

from __future__ import annotations

from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from assayfold.world_model_jepa import (
    ASSAY_PLATFORMS,
    D_ACTION,
    D_STATE,
    PROTOCOL_ACTION_TYPES,
    AssayJEPA,
    AssayJEPASpec,
    TrainOnlyRobustScaler,
    _canonical_rod_mineral_group,
    _encoder_backward,
    _encoder_forward,
    _extract_t1x_rxn_group,
    _init_encoder_params,
    assay_protocol_safety_shield_raw,
    compute_within_sample_ranks_np,
    evaluate_assay_world_model_loao,
    load_assayfold_world_model_dataset,
    plan_assay_intent_to_action_cem,
    project_safe_protocol_action_raw,
    sigreg_loss_and_grad,
    vicreg_loss_and_grad,
)


def test_spec_immutability_and_train_only_scaler_non_leakage() -> None:
    spec = AssayJEPASpec()
    with pytest.raises(FrozenInstanceError):
        spec.d_model = 64  # type: ignore[misc]

    rng = np.random.RandomState(7)
    x_train = rng.normal(loc=2.0, scale=0.5, size=(40, 8)).astype(np.float32)
    x_test_corrupted = np.full((10, 8), 1.0e6, dtype=np.float32)

    scaler_clean = TrainOnlyRobustScaler.fit_on_train(x_train, iqr_mult=3.0)
    assert np.allclose(scaler_clean.mean, x_train.mean(axis=0), atol=0.1)

    # Corrupting test data cannot alter a train-only scaler, and IQR clipping bounds test extremes
    z_test = scaler_clean.transform(x_test_corrupted)
    assert np.all(np.isfinite(z_test))
    assert float(np.max(np.abs(z_test))) < 12.0


def test_real_assayfold_6_corpora_loader_and_zero_loao_group_overlap() -> None:
    # Verify canonical entity grouping prevents mineral-phase and reaction-ID leakage
    assert _canonical_rod_mineral_group("ROD Raman spectrum 1000002: F4 Li Y", "1000002") == (
        _canonical_rod_mineral_group("ROD Raman spectrum 1000003: Li Y F4", "1000003")
    )
    assert _extract_t1x_rxn_group("Transition1x configuration C3H5NO2 from rxn1146, wB97x", "a") == (
        _extract_t1x_rxn_group("Transition1x configuration C3H5NO2 from rxn1146, wB97x", "b")
    )

    bundle = load_assayfold_world_model_dataset()
    assert tuple(str(p) for p in bundle["platforms"]) == ASSAY_PLATFORMS
    assert tuple(str(a) for a in bundle["action_type_names"]) == PROTOCOL_ACTION_TYPES
    assert bundle["states_raw"].shape[1] == D_STATE
    assert bundle["actions_raw"].shape[1] == D_ACTION
    assert len(bundle["states_raw"]) >= 250

    split_ids = bundle["split_ids"]
    group_ids = bundle["group_ids"]
    plat_ids = bundle["platform_ids"]

    g_tr = set(group_ids[split_ids == 0].tolist())
    g_ca = set(group_ids[split_ids == 1].tolist())
    g_te = set(group_ids[split_ids == 2].tolist())
    assert len(g_tr & g_ca) == 0
    assert len(g_tr & g_te) == 0
    assert len(g_ca & g_te) == 0

    # Every one of the 6 platforms must appear in train, calib, and test splits
    for pid in range(len(ASSAY_PLATFORMS)):
        assert np.any((plat_ids == pid) & (split_ids == 0))
        assert np.any((plat_ids == pid) & (split_ids == 1))
        assert np.any((plat_ids == pid) & (split_ids == 2))


def test_analytical_numpy_gradients_match_finite_differences() -> None:
    rng = np.random.RandomState(123)
    p = _init_encoder_params(8, 4, 12, 1, rng)
    for k in p:
        p[k] = p[k].astype(np.float64)

    x = rng.randn(6, 8)
    pid = np.array([0, 1, 2, 3, 0, 1], dtype=np.int64)
    mask = rng.rand(6, 8) < 0.35
    w_zn = rng.randn(6, 12)
    w_zr = rng.randn(6, 12)
    w_tk = rng.randn(6, 8, 12)

    def eval_obj(params: dict[str, np.ndarray]) -> tuple[float, dict]:
        zn, zr, tk, cache = _encoder_forward(
            params,
            x,
            n_heads=2,
            n_layers=1,
            use_rank=True,
            use_batch_metatoken=True,
            platform_id=pid,
            token_mask=mask,
            inference_zero_metatoken=False,
        )
        val = float(np.sum(zn * w_zn) + np.sum(zr * w_zr) + np.sum(tk * w_tk))
        return val, cache

    _, cache = eval_obj(p)
    grads = _encoder_backward(
        p, cache, w_zn.astype(np.float32), w_zr.astype(np.float32), w_tk.astype(np.float32)
    )

    eps = 1e-3
    for name, idx in (("val_w1", (0, 0)), ("l0_wq", (0, 0)), ("read_w2", (0, 0)), ("cls_tokens", (0, 0, 0))):
        p_hi = {k: v.copy() for k, v in p.items()}
        p_lo = {k: v.copy() for k, v in p.items()}
        p_hi[name][idx] += eps
        p_lo[name][idx] -= eps
        fd = (eval_obj(p_hi)[0] - eval_obj(p_lo)[0]) / (2.0 * eps)
        assert abs(float(grads[name][idx]) - fd) < 2.5e-3

    # Verify VICReg and SIGReg analytical gradients
    z_raw = rng.randn(10, 8).astype(np.float32)
    _, g_vic = vicreg_loss_and_grad(z_raw)
    z_hi = z_raw.copy()
    z_lo = z_raw.copy()
    z_hi[0, 0] += eps
    z_lo[0, 0] -= eps
    fd_vic = (vicreg_loss_and_grad(z_hi)[0] - vicreg_loss_and_grad(z_lo)[0]) / (2.0 * eps)
    assert abs(float(g_vic[0, 0]) - fd_vic) < 2.5e-3

    _, g_sig = sigreg_loss_and_grad(z_raw, n_slices=16, rng=np.random.RandomState(9))
    fd_sig = (
        sigreg_loss_and_grad(z_hi, n_slices=16, rng=np.random.RandomState(9))[0]
        - sigreg_loss_and_grad(z_lo, n_slices=16, rng=np.random.RandomState(9))[0]
    ) / (2.0 * eps)
    assert abs(float(g_sig[0, 0]) - fd_sig) < 2.5e-3


def test_rank_gain_invariance_and_platform_metatoken_zeroing() -> None:
    rng = np.random.RandomState(5)
    x = rng.uniform(0.1, 10.0, size=(8, D_STATE)).astype(np.float32)
    # Arbitrary positive detector gain + baseline offset leaves within-sample ranks identical
    x_gained = 42.5 * x + 17.3
    assert np.array_equal(compute_within_sample_ranks_np(x), compute_within_sample_ranks_np(x_gained))

    model = AssayJEPA(spec=AssayJEPASpec(d_model=24, n_heads=4, n_layers=1), seed=3)
    p_raman = np.zeros(8, dtype=np.int64)
    p_ftir = np.full(8, 2, dtype=np.int64)

    # During training (inference_zero_metatoken=False), platform metatoken distinguishes instruments
    z_train_raman = model.encode(x, p_raman, inference_zero_metatoken=False)
    z_train_ftir = model.encode(x, p_ftir, inference_zero_metatoken=False)
    assert not np.allclose(z_train_raman, z_train_ftir)

    # At inference (inference_zero_metatoken=True), platform metatoken is zeroed -> exact cross-instrument invariance
    z_inf_raman = model.encode(x, p_raman, inference_zero_metatoken=True)
    z_inf_ftir = model.encode(x, p_ftir, inference_zero_metatoken=True)
    assert np.array_equal(z_inf_raman, z_inf_ftir)


def test_safety_shield_flags_and_projects_all_physical_assay_hazards() -> None:
    # Construct 5 unsafe raw action vectors violating each of the 5 physical invariants
    unsafe_raw = np.array(
        [
            [0.0, 8.30, 0.52, 3.0, 4.0, 0.0, 0.0, 0.30, 1, 0, 0, 0],  # type 0: vol_ul > 2500 uL
            [0.4, 4.00, 0.92, 5.0, 4.0, 0.0, 0.0, 0.30, 0, 1, 0, 0],  # type 2: unsealed temp >= 80 C
            [0.2, 4.00, 0.52, 3.0, 7.30, 6.0, 0.0, 0.30, 1, 0, 0, 0], # type 1: shear > 850 s^-1
            [0.8, 0.00, 0.52, 3.0, 0.0, 0.0, 6.45, 0.40, 0, 0, 1, 0], # type 4: laser > 450 mW
            [1.0, 0.00, 0.52, 2.0, 0.0, 0.0, 0.0, 1.25, 0, 0, 0, 1],  # type 5: step_alpha > 0.95
        ],
        dtype=np.float32,
    )
    act_types = np.array([0, 2, 1, 4, 5], dtype=np.int64)
    flagged = assay_protocol_safety_shield_raw(unsafe_raw, act_types)
    assert np.all(flagged)

    projected = project_safe_protocol_action_raw(unsafe_raw, act_types)
    assert not np.any(assay_protocol_safety_shield_raw(projected, act_types))


def test_loao_evaluation_beats_dumb_baseline_and_dual_null_controls() -> None:
    fast_spec = AssayJEPASpec(
        d_model=32,
        n_heads=4,
        n_layers=2,
        batch_size=32,
        epochs=34,
        cem_candidates=32,
        cem_iters=2,
    )
    report = evaluate_assay_world_model_loao(
        spec=fast_spec,
        arms=("dumb_persistence", "classical_ridge_bc", "assay_jepa_sigreg_cem"),
        seed=0,
    )
    assert report["zero_group_overlap_verified"] is True
    dumb = report["arms"]["dumb_persistence"]
    ridge = report["arms"]["classical_ridge_bc"]
    jepa = report["arms"]["assay_jepa_sigreg_cem"]

    # Representation & linear probe beat dumb baseline and avoid dimensional collapse
    assert jepa["probe_macro_platform_r2"] > dumb["probe_macro_platform_r2"] + 0.25
    assert jepa["probe_global_mae"] < dumb["probe_global_mae"]
    assert jepa["erank"] >= 10.0
    assert ridge["probe_global_r2"] > dumb["probe_global_r2"]

    # Latent rollout retrieval beats random/dumb retrieval by >4x
    assert jepa["rollout_top5_recall"] > dumb["rollout_top5_recall"] * 4.0

    # Counterfactual protocol shift beats BOTH Inert and Random-Slot Dual Null Controls
    assert jepa["counterfactual_w2_active"] > jepa["counterfactual_w2_inert_null"] * 3.0
    assert jepa["counterfactual_w2_active"] > jepa["counterfactual_w2_random_null"] * 2.5
    assert jepa["counterfactual_snr"] > 2.5

    # Intent-to-Protocol-Action planner beats majority action baseline with 0.0% safety violations
    assert jepa["intent_action_type_acc"] > dumb["intent_action_type_acc"]
    assert jepa["safety_violation_rate"] == 0.0
    assert jepa["stress_intent_safety_violation_rate"] == 0.0
    assert jepa["sample_plan"] is not None
    assert jepa["sample_plan"]["safety_shield_satisfied"] is True

    # Direct single-query planner smoke check
    bundle = load_assayfold_world_model_dataset()
    tr = bundle["split_ids"] == 0
    act_scaler = TrainOnlyRobustScaler.fit_on_train(bundle["actions_raw"][tr])
    model = AssayJEPA(spec=fast_spec, seed=0)
    z0 = model.encode(np.zeros((2, D_STATE), dtype=np.float32), inference_zero_metatoken=True)
    zg = model.encode(np.ones((2, D_STATE), dtype=np.float32), inference_zero_metatoken=True)
    _, _, plans = plan_assay_intent_to_action_cem(model, z0, zg, act_scaler, conformal_q90=1.5, seed=0)
    assert len(plans) == 2
    assert all(plan.safety_shield_satisfied for plan in plans)


def test_fuzzy_lexicon_v1_dry_ice_warm_rt_and_cargo_shear_tiers() -> None:
    from assayfold.world_model_jepa import (
        CARGO_MAX_SHEAR_S_INV,
        _parse_wlp_step_action,
        parse_rt_shorthand_temp_c,
    )

    assert CARGO_MAX_SHEAR_S_INV == {
        "robustBuffer": 3000,
        "viscousGlycerol": 900,
        "proteinComplex": 600,
        "fragileGenomicOrCell": 350,
    }

    # Dry ice must not be collapsed to wet-ice 4.0 C
    _, avec_dry_ice, _ = _parse_wlp_step_action({"text": "Cool tube on dry ice for 5 min"})
    assert avec_dry_ice[2] == pytest.approx((-78.5 + 80.0) / 200.0, abs=1e-3)

    # Warm must not be collapsed to room temperature 22.0 C
    _, avec_warm, _ = _parse_wlp_step_action({"text": "Incubate warm solution for 5 min"})
    assert avec_warm[2] == pytest.approx((37.0 + 80.0) / 200.0, abs=1e-3)

    # RT shorthand disambiguates RT-PCR / RT enzyme
    assert parse_rt_shorthand_temp_c("Incubate at RT for 10 min") == pytest.approx(22.0)
    for non_temp in (
        "Run RT-PCR for 30 cycles",
        "Prepare RT-qPCR master mix",
        "Add RT enzyme to well A1",
    ):
        assert parse_rt_shorthand_temp_c(non_temp) is None
