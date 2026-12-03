"""Single-trajectory data generation and Train-Reference-only feature standardization for MVP-1.5.

Strictly enforces:
  1. Reuses exact MVP-1.1 5-state history & scenario generators (history_length=64, H=32, C=4).
  2. Every context X_i has EXACTLY ONE realized future trajectory Y_i (never resampled).
  3. Independent SeedSequence streams for:
       train_query (1200), train_ref (600),
       val_query (400), val_ref (600),
       cal_query (400), cal_ref (600),
       test_query (600), test_ref_0 (600), test_ref_1 (600), test_ref_2 (600).
  4. Zero episode_id overlap across all query and reference splits.
  5. MVP11FeatureExtractor is fit STRICTLY on train_ref.histories and applied read-only to all other splits.
  6. Training view exposes ONLY (X_train, Y_train, X_train_ref, Y_train_ref) and Val view — NEVER latent states z!
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from experiments.mvp1_1.src.data_generators import (
    BaseScenarioGenerator,
    MVP11Split,
    SharedHistoryModel,
    _sample_states,
    build_calibrated_history_model,
    create_scenario_generator,
)
from experiments.mvp1_1.src.feature_extractor import MVP11FeatureExtractor
from experiments.mvp1_3_structure_scoring.src.metric.metric_model import (
    bundle_to_feature_matrix,
)


@dataclass
class TrainingDataView:
    """Strictly Oracle-free, state-free single-trajectory view passed to trainer.py.

    Contains ZERO latent states z, ZERO posterior probabilities, ZERO Oracle objects, and ZERO test data.
    """

    X_train: np.ndarray        # (N_tr_q, D_in) float32
    Y_train: np.ndarray        # (N_tr_q, H, C_Y) float32 — single future per context
    X_train_ref: np.ndarray    # (N_tr_r, D_in) float32
    Y_train_ref: np.ndarray    # (N_tr_r, H, C_Y) float32 — single future per context
    X_val: np.ndarray          # (N_va_q, D_in) float32
    Y_val: np.ndarray          # (N_va_q, H, C_Y) float32
    X_val_ref: np.ndarray      # (N_va_r, D_in) float32
    Y_val_ref: np.ndarray      # (N_va_r, H, C_Y) float32
    H: int
    C_Y: int


@dataclass
class MVP15DatasetBundle:
    """Full single-trajectory dataset bundle for one (scenario, seed)."""

    scenario: str
    seed: int
    generator: BaseScenarioGenerator
    splits: Dict[str, MVP11Split]
    test_ref_banks: List[MVP11Split]
    feature_bundles: Dict[str, Any]
    test_ref_feature_bundles: List[Any]
    feature_matrices: Dict[str, np.ndarray]
    test_ref_feature_matrices: List[np.ndarray]
    extractor: MVP11FeatureExtractor

    def training_view(self) -> TrainingDataView:
        """Return strictly isolated Training/Validation single-trajectory view (zero states/Oracle/test)."""
        return TrainingDataView(
            X_train=self.feature_matrices["train_query"],
            Y_train=self.splits["train_query"].futures,
            X_train_ref=self.feature_matrices["train_ref"],
            Y_train_ref=self.splits["train_ref"].futures,
            X_val=self.feature_matrices["val_query"],
            Y_val=self.splits["val_query"].futures,
            X_val_ref=self.feature_matrices["val_ref"],
            Y_val_ref=self.splits["val_ref"].futures,
            H=int(self.generator.H),
            C_Y=int(self.generator.C_Y),
        )


def _generate_one_split(
    generator: BaseScenarioGenerator,
    split_name: str,
    n_samples: int,
    seed: int,
    stream_id: int,
    balanced: bool,
) -> MVP11Split:
    """Draw exactly ONE future trajectory Y_i per context X_i using an independent SeedSequence."""
    ss = np.random.SeedSequence([int(seed), 15000 + int(stream_id)])
    rng = np.random.default_rng(ss)
    z = _sample_states(int(n_samples), generator.n_states, balanced=balanced, rng=rng)
    X = generator.history_model.sample_histories(z, rng)
    Y = generator.sample_futures_given_states(z, rng)
    eids = [f"mvp15_{generator.scenario_name}_s{seed}_{split_name}_{i:05d}" for i in range(int(n_samples))]
    return MVP11Split(
        split_name=split_name,
        histories=X,
        futures=Y,
        states=z,
        episode_ids=eids,
    )


def generate_mvp1_5_dataset(
    scenario_name: str,
    seed: int,
    mvp1_1_cfg: Dict[str, Any],
    mvp1_5_cfg: Dict[str, Any],
    history_model: Optional[SharedHistoryModel] = None,
    splits_override: Optional[Dict[str, int]] = None,
) -> MVP15DatasetBundle:
    """Generate all strictly independent single-trajectory splits and fit feature extractor on train_ref ONLY."""
    data_cfg = mvp1_1_cfg["data"]
    hm = history_model if history_model is not None else build_calibrated_history_model(data_cfg)
    gen = create_scenario_generator(scenario_name, data_cfg, history_model=hm)

    sp_cfg = dict(mvp1_5_cfg["data"]["splits"])
    if splits_override:
        sp_cfg.update({k: int(v) for k, v in splits_override.items()})

    balanced = bool(mvp1_5_cfg["data"].get("balanced_states", True))
    use_stft = bool(mvp1_5_cfg["model"].get("use_stft_features", True))

    named_specs = [
        ("train_query", int(sp_cfg["train_query"]), 0),
        ("train_ref", int(sp_cfg["train_ref"]), 1),
        ("val_query", int(sp_cfg["val_query"]), 2),
        ("val_ref", int(sp_cfg["val_ref"]), 3),
        ("cal_query", int(sp_cfg["cal_query"]), 4),
        ("cal_ref", int(sp_cfg["cal_ref"]), 5),
        ("test_query", int(sp_cfg["test_query"]), 6),
    ]

    splits: Dict[str, MVP11Split] = {}
    seen_ids = set()
    for name, n_cnt, stream_id in named_specs:
        sp = _generate_one_split(gen, name, n_cnt, seed=seed, stream_id=stream_id, balanced=balanced)
        if seen_ids.intersection(sp.episode_ids):
            raise RuntimeError(f"Episode ID overlap detected in split {name}!")
        seen_ids.update(sp.episode_ids)
        splits[name] = sp

    n_banks = int(sp_cfg["test_ref_banks"])
    ref_size = int(sp_cfg["test_ref_size"])
    test_ref_banks: List[MVP11Split] = []
    for b in range(n_banks):
        bname = f"test_ref_bank{b}"
        sp_b = _generate_one_split(gen, bname, ref_size, seed=seed, stream_id=100 + b, balanced=balanced)
        if seen_ids.intersection(sp_b.episode_ids):
            raise RuntimeError(f"Episode ID overlap detected in {bname}!")
        seen_ids.update(sp_b.episode_ids)
        test_ref_banks.append(sp_b)

    # Fit feature standardizer STRICTLY on train_ref.histories (Section 4.4)
    extractor = MVP11FeatureExtractor(mvp1_1_cfg["features"])
    train_ref_bundle = extractor.fit_transform(splits["train_ref"].histories)

    feature_bundles: Dict[str, Any] = {"train_ref": train_ref_bundle}
    feature_matrices: Dict[str, np.ndarray] = {
        "train_ref": bundle_to_feature_matrix(train_ref_bundle, use_stft=use_stft)
    }
    for name, sp in splits.items():
        if name == "train_ref":
            continue
        fb = extractor.transform(sp.histories)
        feature_bundles[name] = fb
        feature_matrices[name] = bundle_to_feature_matrix(fb, use_stft=use_stft)

    test_ref_feature_bundles: List[Any] = []
    test_ref_feature_matrices: List[np.ndarray] = []
    for sp_b in test_ref_banks:
        fb = extractor.transform(sp_b.histories)
        test_ref_feature_bundles.append(fb)
        test_ref_feature_matrices.append(bundle_to_feature_matrix(fb, use_stft=use_stft))

    return MVP15DatasetBundle(
        scenario=scenario_name,
        seed=int(seed),
        generator=gen,
        splits=splits,
        test_ref_banks=test_ref_banks,
        feature_bundles=feature_bundles,
        test_ref_feature_bundles=test_ref_feature_bundles,
        feature_matrices=feature_matrices,
        test_ref_feature_matrices=test_ref_feature_matrices,
        extractor=extractor,
    )


def subset_split_and_bundle(
    split: MVP11Split,
    feat_bundle: Any,
    feat_matrix: np.ndarray,
    sub_size: int,
):
    """Take nested leading subset [:sub_size] from a shuffled Reference Bank (shared identically across all methods)."""
    from dataclasses import replace

    k = int(sub_size)
    if k > len(split):
        raise ValueError(f"Requested sub_size={k} > bank size {len(split)}")
    sub_sp = MVP11Split(
        split_name=f"{split.split_name}_n{k}",
        histories=split.histories[:k],
        futures=split.futures[:k],
        states=split.states[:k],
        episode_ids=split.episode_ids[:k],
    )
    sub_fb = replace(
        feat_bundle,
        time_features=feat_bundle.time_features[:k],
        freq_features=feat_bundle.freq_features[:k],
    )
    return sub_sp, sub_fb, feat_matrix[:k]
