# Evidence inventory at sprint start

Snapshot date: 2026-08-26

Latest consolidated status: [2026-10-11 material-transfer-v7 and web results](material_transfer_20261011/README.md).
The dated sections below retain historical observations; later sections supersede
earlier pending-work statements.

## 2026-09-19 E7 correction of E6 cavity regression

- traced the white triangular cut-wall defect to plate-contaminated crumb
  donors amplified by hard latent projection;
- completed corrected-donor hard/soft runs with identical prompt/seed/geometry,
  21 frames each, one pipeline load each, and 98/98 verified file records;
- visible-wall low-saturation diagnostic changed from E6 40.30% to 0% in both
  E7 variants; this is a specific defect metric, not photographic success;
- a separate per-frame compositor restores original background outside current
  operation support; the soft candidate remains limited by floor/shadow quality;
- five new and seven existing focused tests pass; all historical evidence kept.

Result: [E7 diagnosis and correction](E7_CAVITY_FIX_RESULT_20260919.md).

## 2026-09-17 E5 shared bite/remain consistency diagnostic

- implemented one shared manual removal volume that produces the moving cake
  payload, two remaining cut walls, plate floor and lift-conditioned repair
  support;
- completed two controlled 21-frame gp40 runs with exact protected-pixel
  preservation and zero hash mismatch across 48 manifest records per run;
- the original-state reference regenerated food at the source, while the
  cavity-state reference exposed an empty notch and plate floor;
- the latter still has planar/triangular cut walls and partial payload/cavity
  image-space overlap, so photographic success and 3D superiority remain
  unestablished.

Result: [E5 bite/remain diagnostic](e5_bite_remain_consistency_v1_20260917.md).

## 2026-09-17 E4 source-cavity completion pilot

- One additional source-only VACE pass on the frozen E3 synthetic cake sequence;
  the dynamic mask preserves the planned lifted bite and all outside pixels.
- 21 raw and 21 projected frames, one pipeline load, 50 remote/local file hashes
  matched; three mask/compositor tests passed.
- Cut faces appear more continuous, but cavity shading is too dark and fine crumb
  detail is smoothed; no clear overall naturalness improvement is established.
- The regular notch follows the pre-cut input; future scooped-bite experiments
  need a shared removal geometry for the carried piece and remaining material.

Result: [E4 source cavity pilot](e4_source_cavity_v1_20260917.md).

## 2026-09-13 Day 25 completed four-case ablation

- completed and verified all 47 new generation jobs and combined them with 13
  hash-locked seed-1 cells into a complete 60-cell matrix;
- rehashed 282 newly generated files with zero mismatch and confirmed one
  pipeline load per case, 21 frames, 20 steps and exact protected pixels;
- internal review supports the necessity of an explicit motion proxy over
  native input but finds `0/4` clear relative3D-over-planar gains and `0/4`
  clear material-adaptive-over-fixed gains;
- kept held-out effectiveness locked and moved the question to the frozen
  20-image Day 32 development pilot.

Result: [Day 25 ablation result](DAY25_SAME_CONDITION_ABLATION_RESULT_20260913.md).
Machine records: `day25_ablation_collection_verified_v1.json`,
`day25_ablation_matrix_verified_v1.json`, and
`day25_same_condition_ablation_result_v1.json`.

## 2026-09-13 Day 32 material-policy pilot freeze and resource block

- froze a four-shard, 20-image, three-seed development pilot with 210 unique
  native/planar/fixed-relative3D/material-adaptive VACE generations;
- verified the config, runner, dependency and Day 31 dataset hashes on gp39;
- preserved a launch-time gp39 resource block and a later shared-path
  fail-closed shard-a attempt; shard_b passed gp40 GPU1 preflight and entered
  pipeline loading, while shard_a has no output and requires a new retry path;
- kept the 40-image test split locked pending complete pilot evidence.

Plan and resource record: [Day 32 material-policy pilot](DAY32_MATERIAL_POLICY_PILOT_PLAN_20260913.md).

## 2026-09-13 Day 31 family-template control pilot

- generated deterministic planar and relative-3D 21-frame controls for all 20
  pilot images, balanced 5/5/5/5 across liquid, granular, strand and
  strand-contact families, with no per-image parameter tuning;
- copied and rehashed all 180 manifest-recorded files (88,384,357 bytes) with
  zero mismatch and exact protected-pixel preservation;
- internal review accepts the schematic geometry only as VACE intervention
  input, not as a final image, target, annotation or effectiveness result;
- kept all 40 held-out test images locked pending complete Day 25 review and a
  frozen material-level VACE-scale rule.

Result: [Day 31 control pilot](DAY31_FAMILY_TEMPLATE_CONTROLS_PILOT_20260913.md).
Machine record: `day31_family_template_controls_pilot_v1.json`.

## 2026-09-13 Day 25 v2 retry launch and Day 30 held-out readiness

- gp40 GPUs 0/1 passed the resource gate and the new rice/cake v2 workers both
  passed runner preflight and entered pipeline loading; this is launch evidence,
  not completion evidence, and continuous polling was stopped as requested;
- all 40 frozen real held-out canonical inputs are present on gp40 with 40/40
  SHA-256 matches and the planned 10/10/10/10 family balance;
- all 40 annotations remain pending, and the Day 25 review plus material-level
  Ours rule are not yet complete, so no held-out output was generated.

Results: [Day 30 held-out input readiness](DAY30_HELDOUT_INPUT_READINESS_20260913.md).
Launch record: `day25_same_condition_ablation_v2_retry_launch_20260913.json`.

## 2026-09-13 Day 25 rice/cake resource-preflight failure

- existing ramen `15/15` and soup `10/10` Day 25 conditions are complete;
- fresh rice/cake launches were safely blocked when another user occupied gp40
  after the read-only audit but before runner preflight;
- no rice/cake output root or model inference was created, no process was
  disturbed, and all four failure-evidence hashes match locally;
- v1 failure paths are preserved; any retry requires new versioned paths and an
  explicit user decision.

Result: [Day 25 gp40 resource failure](DAY25_SAME_CONDITION_ABLATION_GP40_RESOURCE_FAILURE_20260913.md).

## 2026-09-13 Day 29 available-baseline statistics and blind-package start

- the 12 ChordEdit and 12 Qwen development outputs were aggregated without
  dropping failed seeds, using 10,000 percentile-bootstrap draws clustered by
  the four source cases;
- Qwen has internal non-blind rates `3/12` action, `12/12` photo, `0/12`
  preservation and `0/12` strict end-to-end; ChordEdit has `0/12`, `1/12`,
  `12/12` and `0/12`, respectively;
- three independently shuffled 24-item final-image packages and blank ballots
  are ready; the method mapping is stored separately and no independent reviewer
  score has yet been collected;
- the intervals are descriptive for four selected case clusters and are not
  held-out or population-level inference;
- gp38--gp42 were unreachable at the SSH banner stage, so the frozen Day 25
  47-generation ablation did not start and the 40-image held-out set remains
  correctly locked.

Result: [Day 29 available-baseline statistics](DAY29_AVAILABLE_BASELINE_STATISTICS_20260913.md).

## 2026-09-13 Day 28 Qwen utensil-only refinement diagnostic

- one offline Qwen-Image-Edit-2511 pipeline generated one fixed-seed local
  proposal for ramen chopsticks, soup spoon, fried-rice spatula and cake fork;
- the run used a safe gp40 RTX A6000 and completed four candidates in 968.72
  seconds with no download, retry, seed replacement or best-of selection;
- all candidates were registered to protected crop pixels and composited only
  inside frozen utensil masks; outside-support maximum difference is zero in
  every case;
- all 55 remote/output/runtime SHA-256 checks matched locally;
- internal unblinded review found modest material improvement for ramen, soup
  and cake, but not for rice; every case failed at least one frozen automatic
  gate, so zero candidates were promoted and all formal finals rolled back;
- this is a selected development diagnostic, not independent human evaluation
  or evidence of held-out generalization, superiority or physical correctness.

Result: [Day 28 Qwen utensil refinement](DAY28_QWEN_UTENSIL_REFINEMENT_RESULT_20260913.md).

## 2026-09-12 Day 27 direct-input Qwen-Image-Edit baseline

- the complete local Qwen-Image-Edit-2511 package ran offline on the same ramen,
  soup, fried-rice and synthetic-cake development inputs, with seeds 1--3 and
  one candidate per seed;
- gp40 RTX A6000 GPU 6 passed all 28 resource and integrity checks; all 12
  outputs completed in 2422.839 seconds with one pipeline load, no downloads,
  no retries and no seed replacement;
- all 62 remote output files and four supporting preflight/log/config/runner
  files matched the downloaded SHA-256 values;
- the full repository gate passed 220 tests, parsed 655 JSON files and verified
  all frozen override hashes;
- `raw_qwen.png` is the actual external-editor endpoint. Internal non-blind
  counts are `3/12` Action Success, `12/12` Photo Success, `0/12` exact
  Preservation Success and `0/12` Strict End-to-End Success;
- source-space hard compositing after the global Qwen edit truncates long
  utensils and creates seams because the edited frame is not registered to the
  old mask. Those `final.png` files are retained only as a failed
  post-processing diagnostic and receive no generator-preservation credit;
- Qwen is no longer a missing named baseline. FLUX Kontext, ChronoEdit,
  independent blinded evaluation and the held-out benchmark remain incomplete.

Result: [Day 27 Qwen-Image-Edit direct-input baseline](DAY27_QWEN_IMAGE_EDIT_DIRECT_BASELINE_RESULT_20260912.md).

## 2026-09-12 Day 26 direct-input ChordEdit baseline

- the complete local ChordEdit/SD-Turbo package ran as a direct original-image
  editor on the same ramen, soup, fried-rice and synthetic-cake inputs used by
  the current ablation, with three frozen seeds and one candidate per seed;
- gp40 RTX A6000 GPUs 2--5 passed fresh preflights; all 12 outputs completed
  with one pipeline load per case and no downloads or seed replacement;
- all 72 remote files matched their downloaded SHA-256 values, and every output
  preserved pixels outside its declared support exactly;
- internal non-blind diagnostic counts were `0/12` Action Success, `1/12`
  Photo Success, `12/12` Preservation Success and `0/12` Strict End-to-End;
- typical failures were missing/truncated/malformed utensils, unsupported food,
  duplicated fork or chopstick fragments and local support-boundary artifacts;
- this closes one available external-editor development baseline, not the full
  strong-model comparison. The later Day 27 run adds Qwen-Image-Edit; FLUX
  Kontext and ChronoEdit remain unavailable, and the held-out test remains
  locked pending the frozen Ours rule.

Result: [Day 26 ChordEdit direct-input baseline](DAY26_CHORDEDIT_DIRECT_BASELINE_RESULT_20260912.md).

## 2026-09-12 Day 23/24 local refinement and matched soup ablation

- the complete local ChordEdit/SD-Turbo weights were hash-audited and one
  frozen soup-relative3D appearance candidate ran on an admitted gp40 A6000;
- the candidate preserved every pixel outside its hard support and retained
  edge cosine `0.8639`, but changed `99.9197%` of support pixels and generated
  a second spoon-like object; both the automatic and semantic gates failed;
- the rollback worked: the pre-refinement and final PNG share SHA-256
  `324bf43f37316c615db203f855e505595d7b14adb743d731ebfccffad51b07b2`;
- the matched native/planar/relative-3D soup review supports the need for an
  explicit motion proxy in this one case because native input produced no
  spoon, while both proxy arms did;
- planar and relative-3D remained visually similar and neither passed photo
  realism or clearly established source change, so no 3-D-over-2-D claim is
  supported.

Results: [local-refinement negative pilot](DAY23_GEOMETRY_LOCKED_CHORDEDIT_REFINEMENT_RESULT_20260912.md)
and [matched soup ablation](DAY24_NATIVE_PLANAR_RELATIVE3D_SOUP_COMPARISON_20260912.md).

## 2026-09-12 Day 21 realism and cross-method evaluation status

- a matched scale-only diagnostic completed six new soup/rice/cake conditions;
  all 54 remote output files were rehashed locally with zero mismatch;
- lowering VACE scale improved final-image appearance clearly for rice and cake,
  but only cake scale `0.6` passed the strict final-image gate and no case passed
  the full temporal-action gate;
- the result supports material-adaptive control strength with semantic rollback
  as the next design, not a universal lower-scale setting;
- the existing four-anchor single-seed GeoEdit/VACE/FoodStateEdit evidence was
  consolidated into a hash-verified five-column grid and descriptive table;
- Vanilla GeoEdit remains the only executed external-method baseline: its
  internal pilot count is `1/4` provisional action and `0/4` photo success;
- this was the status before Day 27. Qwen-Image-Edit now has matched native
  outputs; FLUX Kontext and ChronoEdit remain missing, and the held-out,
  independently blinded benchmark gate remains failed.

Results: [realism scale sweep](DAY21_REALISM_SCALE_SWEEP_RESULT_20260912.md) and
[cross-method evaluation status](DAY21_CROSS_METHOD_EVALUATION_STATUS_20260912.md).

## 2026-09-12 Day 11 post-outage gp40 reproduction

- restored the frozen dataset, runtime and LoRA checkpoints after `/tmp` was
  cleared, then byte-verified all 35 restored files before inference;
- admitted only idle gp40 RTX A6000 GPU 4 after fail-closed host/GPU preflight;
- completed both samples serially, five conditions each, with one pipeline load,
  21 frames, seed 1 and zero outside-support pixel change;
- verified all 45 downloaded artifact/evidence files against remote SHA-256;
- manual contact-sheet review found `0/2` clear semantic improvements and `0/2`
  clear photo-realism improvements; the spoon output duplicates garnish instead
  of demonstrating conserved transfer;
- reproduced the earlier negative decision without claiming bit-identical
  outputs. Balanced expansion and blind-fork evaluation remain blocked.

Result: [day11 gp40 reproduction review](day11_phase_action_checkpoint_sweep_gp40_retry_v2_20260911T144335Z/REVIEW.md).

## 2026-09-09 Day 20 non-noodle presentation results

- six paired soup/rice/cake conditions are complete and locally verified;
- the original Day 19 eight-condition batch remains a preserved BrokenPipeError
  failure after five conditions; only cake relative3d was recovered, no noodles;
- 51 output files and one preflight match remote hashes; each video has 21
  decoded frames, and each separate run loaded one pipeline;
- fixed-frame review finds identifiable action prototypes, but hard utensil
  boundaries, ambiguous support and source updates persist; no clear 3D gain;
- real previously-used soup/rice and synthetic cake are reported separately;
- 180 tests pass; two-day plan distinguishes contributions and potential social
  value; no public image upload and no automatic heartbeat reactivation.

Result: [DAY20_NON_NOODLE_RESULTS_20260909.md](DAY20_NON_NOODLE_RESULTS_20260909.md).

## 2026-09-08 Day 17/18 high-lift support repair

- Day 17 raised the specified pinch displacement from 64.181 to 150.314 px;
  these are scaffold values, not measured generated displacement;
- its final compositing alpha hid raised sticks already present in native
  generation; identical-raw reprojection isolated this concrete defect;
- full swept support increased the nonzero area only from 16.19% to 17.99%;
- one frozen same-seed VACE rerun retained the high-lift utensil and made the
  clipped handles more continuous, with 21 frames and one pipeline load;
- two-stick pinch separation, bowl attachment and photo realism remain
  unestablished; the finding is a local engineering repair, not learned efficacy;
- eight output files plus preflight matched remote SHA-256, with six Day 17
  baseline artifacts also reverified. Automatic execution remains paused.

Result: [DAY18_HIGH_LIFT_SUPPORT_REPAIR_20260908.md](DAY18_HIGH_LIFT_SUPPORT_REPAIR_20260908.md).

## 2026-09-07 Day 16 geometry-prompted SAM3 observer pilot

- relative-3D boxes and positive/negative points corrected the Day 15
  whole-bowl strand mask failure; seven of nine frozen gates passed;
- matched planar outputs had geometry-aligned lifted-strand IoU 0, while the
  three relative-3D outputs reached 0.695--0.728;
- source, strand-erasure and solid-block controls were 0.319, 0.299 and 0.267,
  versus 0.779 for the synthetic geometry control;
- the observer still merged the two chopsticks, and topology-weighted step 32
  did not beat relative-3D LoRA-off (0.7246 versus 0.7284 strand IoU);
- this is a preliminary seen-synthetic relative-3D representation signal, not
  independent VACE effectiveness evidence; no VACE inference ran.

Result: [DAY16_GEOMETRY_PROMPTED_SAM3_RESULT_20260907.md](DAY16_GEOMETRY_PROMPTED_SAM3_RESULT_20260907.md).

## 2026-09-07 Day 15 frozen SAM3 observer pilot

- the existing direct SAM3 image model and 3.45 GB checkpoint were found in
  persistent storage and used offline without Qwen or model downloads;
- the frozen one-image pilot covered source, synthetic target, five existing
  Day 13 outputs and three no-edit/erasure/solid-block counterfactuals;
- only 3/9 prerequisite gates passed: strand prompts segmented most of the bowl,
  the synthetic target had no chopstick candidate, and erasure contrasts failed;
- generated images sometimes produced a chopstick mask, but two separate stick
  instances were not established and the invalid observer cannot rank methods;
- no VACE inference ran; geometry-cropped or instance-conditioned observation
  with independent labels is required before any guidance integration.

Result: [DAY15_SAM3_OBSERVER_RESULT_20260907.md](DAY15_SAM3_OBSERVER_RESULT_20260907.md).

## 2026-09-07 Day 14 contact-guidance observer feasibility

- read-only audit confirmed safe A6000 resources on gp38/gp39/gp40;
- three CPU synthetic-mask arms tested fixed versus phase/visibility-aware constraints;
- the visibility-aware objective retained known occlusion while reducing visible-break error;
- the analytic RGB observer preferred a uniform noodle-colored block and failed all four
  semantic counterfactual checks; no VACE inference was launched;
- a curve/target overlay exposed an additional alignment issue for independent review.

Result: [DAY14_CONTACT_GUIDANCE_OBSERVER_RESULT_20260907.md](DAY14_CONTACT_GUIDANCE_OBSERVER_RESULT_20260907.md).

## 2026-09-06 Day 13 relative-3D topology-weighted diagnostic

- three matched 32-step arms completed with identical trainable initialization
  aggregate and recorded row/timestep/noise sequence;
- all six checkpoints passed 160-tensor structure and 80-layer official-load
  validation;
- one resident pipeline completed all five 21-frame conditions with exact
  outside-support preservation;
- weighted versus matched relative3D-uniform improved topology and pinch MAE by
  only 2.22% and 2.83%, below the precommitted 5%/5% gate;
- technical visual inspection found no clear semantic separation; two-person
  anonymous review package is ready but cannot reverse the failed numeric gate;
- conclusion: clean negative primary result with a small directional trend;
  no blind fork or balanced expansion is unlocked.

Result: [DAY13_FLEXIBLE_COMPLETION_RESULT_20260906.md](DAY13_FLEXIBLE_COMPLETION_RESULT_20260906.md).

## Validated evidence

### Noodle geometry benchmark

- frozen-SAM strand selection and deterministic geometry: 3/3 hard pass;
- natural appearance completion with the earlier VACE backend: 1/3;
- conclusion: the geometry front end generalizes across three audited images,
  but the appearance backend does not yet generalize.

Historical report: `../BENCHMARK_V2_REPORT.md` in the experiment root.

### Controlled liquid fill

- one controlled clear-broth fill case is a strict end-to-end pass;
- liquid/garnish decomposition and no-warm inference removed the major seam;
- real soup-image generalization is not validated.

### Spoon-scooping staged pilot

- one controlled source, one formal seed, four internal schedules;
- best schedule: rigid 18, material 8, 21 frames, 20 steps, no warm start;
- action-region proxy MAE: 19.293 to 11.411 (40.9% reduction);
- rigid tolerant-edge F1: 0.767 to 0.858 (11.9% relative increase);
- hard semantic/structural gate: pass;
- strict photorealism: partial because reflection/contact shadow remain soft.

### Universal state prototype

- liquid volume solver: state-only pass;
- granular mass/component solver: state-only pass;
- ramen adapter: action pass, photo incomplete;
- conclusion: shared state schema exists, but shared image rendering does not.

## Missing evidence

- no fork/pasta case;
- no rendered fried-rice case;
- no 60-case frozen test set;
- no three-seed formal protocol;
- no same-control comparison against three or more strong baselines;
- no blind multi-reviewer physical-realism study;
- no independent test proving that proxy similarity equals physical success;
- no clean release commit before this paper workspace.

## Reporting rule

Pilot metrics may motivate hypotheses and schedule choices. They may not be
combined with the future frozen test set as if they were held-out evidence.

## Sprint additions through Day 4

This section updates the dated sprint-start snapshot without rewriting it.

- The frozen 60-case benchmark, canonical input hashes, four pilot anchors, and
  Day 3 no-edit/vanilla/unified smoke runs are now tracked in this repository.
- Day 3 stochastic controls completed `8/8`; provisional action success was
  `1/4` for vanilla GeoEdit and `0/4` for the unified same-proxy control.
- Day 4 staged v1 completed `4/4` with exact outside-mask preservation but had
  `0/4` provisional action and photo success, so it is closed as a negative
  pilot and is not eligible for seed/test expansion.
- The Day 4 overlap audit identifies shorter-window shadowing as the next
  implementation target. These remain pilot diagnostics, not formal held-out
  claims.
- The controlled exclusive-mask follow-up removed that shadowing but retained
  `0/4` action success. This isolates the next bottleneck to the proxy/backend
  representation interface rather than mask overlap alone.

## Sprint additions through Day 6

- Geometry lock and material render preserve the declared action topology on
  `4/4` anchors, but both remain `0/4` for strict photo realism.
- Native VACE with a repeated static proxy is `0/4` for action and photo
  success, so disabling GeoEdit TTM does not solve thin-structure loss.
- Deterministic dynamic-multikey VACE is also `0/4` after the frozen final-mask
  projection, but it retains a solid utensil trajectory on all four anchors.
- The raw frozen ramen frame contains two separate chopsticks and one lifted,
  bowl-connected noodle. Exact final-mask projection removes most of the sticks
  because the generated geometry drifts outside that narrower support. This is
  a positive diagnostic signal, not a reported action success.
- The next eligible work is one support-aware diagnostic. No current negative
  pilot is eligible for additional seeds or the frozen 60-case test set.
- The post-hoc motion-union projection diagnostic confirms the support mismatch
  for ramen: two chopsticks and a lifted noodle are retained, but the broader
  support and residual noodle ghosting prevent a formal success claim. The
  larger support does not repair soup, rice, or pasta semantics.

## Sprint additions through Day 7

- The two-sample high-noise VACE-LoRA infrastructure smoke completed on gp39:
  two optimizer steps, two hash-locked checkpoints, and a normal exit.
- The final rank-8 adapter has 160 finite BF16 tensors in 80 complete A/B
  pairs; the offline official VACE loader updated all 80 targeted tensor pairs.
- This closes only the adapter plumbing gate. Targets equal controls, so the
  run supplies no evidence for action correctness, generalization, or photo
  realism and is not a new visual baseline.

## Sprint additions through Day 8

- The method core is now explicit: construct the utensil and food motion in
  3-D, resolve contact and visibility there, project it into a temporal 2-D
  control, and use the learned backend only for appearance rendering.
- The first non-noodle 3-D pilot covers the frozen pasta/fork anchor. It
  projects one rigid fork plus four plate-connected spaghetti strands over 21
  frames with depth-tested front/back crossings around the fork.
- The selected frame has fork depth `0.82`, helix depth range
  `[0.80128, 0.83872]`, reprojection error below `1.3e-13` pixels, and zero
  pixel change outside the declared motion support.
- This is a geometry-control pass, not an image-editing success. The fork case
  uses relative 3-D and a normalized pinhole camera; only the preserved ramen
  experiment currently contains reconstructed VGGT scene geometry.
- The frozen same-seed VACE comparison completed on gp39: 36/36 passing
  preflight checks, one pipeline load, 21 decoded frames, and zero pixel change
  outside the Day 8 motion support.
- Relative-3-D conditioning improves the Day 6 malformed spoon-like head into
  one recognizable fork with a coherent trajectory. It still produces no
  wrapped, lifted, plate-connected spaghetti, so strict action and photo
  success remain `0/1`.
- The raw comparison shows the same conclusion before exact projection. The
  positive result is therefore limited to rigid utensil topology; the current
  bottleneck is deformable food rendering and utensil-food binding.
- This negative single-anchor render is closed without seed or test-set
  expansion. The next eligible gate is non-identity action supervision for the
  VACE adapter, not additional hand-designed geometry alone.

## Sprint additions through the Day 9 result

- A stricter target audit found zero real-photo action targets suitable for
  formal adapter training. Exactly two synthetic ImageGen pseudo-targets are
  eligible for a claim-limited mechanism pilot: chopsticks/udon and spoon/broth.
- The older case-20 natural VACE frame is no longer eligible as action
  supervision under the current visible-lift gate; its pronounced oracle lift
  collapses to a short bowl-edge contact. This does not invalidate the separate
  deterministic geometry checks.
- The first complete raw-oracle dataset changed roughly 96%--99.9% of pixels
  and was rejected. The frozen v3 data changes only bounded action supports
  (5.086% and 6.961%) and preserves every pixel outside them exactly for both
  target and control.
- Pasta/fork occurs zero times in training. It remains the blind same-seed
  LoRA-off/on mechanism test after checkpoint validation.
- The adapter pilot is frozen at two pseudo-targets, rank 8, 16 optimizer steps,
  offline existing models only. Training and official checkpoint validation
  completed on gp39; the final checkpoint has 80 finite, nonzero LoRA pairs.
- The first full-pipeline LoRA run exposed a frozen-runtime incompatibility:
  the stock low-VRAM hot-loader patched zero VACE layers, producing files
  byte-identical to Day 8. The failure is preserved and excluded from adapter
  quality conclusions.
- Corrected inner-block injection reached all 80 high-noise VACE targets. The
  LoRA-on result then differed numerically from LoRA-off while preserving every
  pixel outside the motion support, proving that the adapter reached inference.
- The blind action still failed. Across six key frames, the fork presses into
  sauce but never wraps, lifts, or retains a plate-connected spaghetti strand.
  Strict action/contact and photo success remain `0/1`; no generalization claim
  is allowed.
- The next gate is a seen-family LoRA-off/on evaluation on the udon and broth
  training anchors, separating underfitting from cross-family transfer failure.

## Sprint additions through the Day 10 seen-family diagnostic

- Both frozen seen-family comparisons completed with one pipeline load per
  worker, all 80 high-noise VACE LoRA branches active, 21 frames per condition,
  and exact preservation outside the edit support.
- The udon/chopsticks result is slightly farther from its target with LoRA and
  still contains neither two chopsticks nor a lifted noodle.
- The broth/spoon result is 0.27% closer to its target with LoRA, but the same
  coherent spoon-with-broth action is already present with LoRA disabled. It is
  a useful base-renderer single-sample success, not an adapter gain.
- Across both seen families there are `0/2` visible semantic improvements from
  LoRA-on. The current adapter is therefore underfit, rather than failing only
  through cross-family transfer to fork/pasta.
- All reviewed video frames are effectively static. Repeating a final target
  for 21 training frames did not supervise approach, contact, acquisition, and
  lift as temporal events.
- The next eligible experiment is a bounded phase-varying overfit sanity test.
  Another blind fork run or broad benchmark expansion is not yet justified.

## Sprint additions through Day 11 training

- The two seen synthetic targets now contain explicit source, approach,
  contact, lift, and final-hold phases instead of one repeated final image.
- The frozen 64-step high-noise VACE-LoRA run completed on gp40 using only
  existing offline models. Checkpoints were saved at steps 16, 32, 48, and 64.
- The final checkpoint contains 160 finite BF16 tensors in 80 complete rank-8
  pairs, and the official VACE loader updated all 80 intended targets.
- This closes the training/plumbing portion of the overfit sanity gate only.
  Semantic learning and photo realism have not yet been evaluated.
- The next required experiment is the same-seed LoRA-off and four-checkpoint
  sweep on both seen phase-varying samples. A blind fork rerun and balanced
  multi-family expansion remain blocked until a clear seen semantic gain.
- That five-condition sweep is now hash-frozen. Its first launch produced no
  evaluable condition: the spoon preflight correctly rejected a newly occupied
  GPU, while the udon worker preserved an OOM after a separate process occupied
  its GPU between preflight and model startup. These are resource-race records,
  not semantic or photo-quality evidence; conflict-free retries remain pending.

## Sprint additions through the Day 11 checkpoint sweep

- A conflict-free serial retry completed both seen synthetic samples on gp39
  using the frozen seed, 21 frames, 20 inference steps, VACE scale 1, and TTM
  disabled. Each sample loaded the pipeline once and preserved every pixel
  outside the frozen support exactly.
- All 36 manifest-recorded outputs were pulled back and rehashed with zero
  mismatches. The retry used new output and preflight paths and did not
  overwrite either the preserved gp40 failures or the mismatched older gp39
  LoRA directory.
- Udon target-support MAE improves monotonically from 13.6511 at LoRA-off to
  11.9998 at step 64, but the phase/contact review shows no clearer pinch,
  payload acquisition, connected lift, or final hold.
- Broth is numerically best at step 16 (20.9574 versus 21.2355 LoRA-off), but
  the visible spoon action already occurs with LoRA disabled. Steps 48 and 64
  add a pale/translucent spoon-bowl artifact and are less photographic.
- The conservative result is `0/2` clear semantic gains and `0/2` clear photo
  gains. The seen synthetic overfit-capacity gate is negative; balanced family
  expansion and another blind fork evaluation remain blocked.
- This result cannot support claims about generalization, real data, physical
  correctness, or paper-level photo realism.

## Sprint additions through the Day 12 isolation result

- Dedicated udon-only and broth-only adapters were compared at step 32 against
  the shared Day 11 step 64 checkpoint at the same 32 selected-sample
  exposures. Dedicated step 64 remains an additional capacity probe only.
- Both five-condition sweeps completed serially on a conflict-free gp38 A6000,
  with one pipeline load per sample, 21 frames per condition, and exact
  outside-support preservation.
- All 40 pulled run-package files, 36 manifest-recorded outputs, and 14
  supporting evidence files were rehashed with zero mismatch. A client-side
  SSH reset during the spoon observation did not stop the remote worker; the
  fresh remote run completed all conditions normally.
- Udon dedicated step 32 is numerically worse than shared step 64 and has no
  clearer pinch, acquisition, connected lift, or hold.
- Broth dedicated step 32 is numerically and visually cleaner than the degraded
  shared step 64 result, but the same visible spoon action already occurs with
  LoRA disabled. Later dedicated checkpoints reintroduce a pale spoon-rim
  artifact.
- The matched interference diagnosis is not supported: clear semantic gain is
  `0/2`, and clear photo-realism gain over LoRA-off is `0/2`. Balanced expansion
  and blind fork evaluation remain blocked.
- This is only a seen synthetic single-sample isolation result; it cannot
  support claims about generalization, real data, physical correctness, or
  paper-level photo realism.

## Day 13 implementation and 2026-09-05 outage snapshot

- The relative-3D udon dataset, three topology masks, matched training entry
  point, preflight, and evaluation implementation are hash-frozen in
  `configs/flexible_completion_execution_v1.json`.
- Prior task observations recorded complete 32-step planar-uniform and
  relative3d-uniform training. These Day 13 remote checkpoints have not been
  pulled and verified in this local consolidation.
- Topology-weighted v3 was launched remotely; its completion is unknown.
  User-confirmed server power interruption prevents reading current evidence.
- The five-condition evaluation has not started. No positive contribution or
  Day 13 visual-quality result is asserted.
- Local Day 11/12 evidence and Day 13 frozen inputs are organized by
  `scripts/package_local_progress.ps1`; generated package:
  `artifacts/local_progress_20260905_v1/`. The package contains selected figures
  and reports, not a complete backup of remote training outputs.
