# Engineering Black Box (Level 2 Workspace)

This directory is reserved for **Level 2 — The Black Box & Efficiency Challenge**.

Once Level 2 unlocks (after passing `npm run validate -- --level 1`), open `assessment/level-02/TASK.md` and inspect `assessment/level-02/shift-records/`. Save your structured handover (`handover.json`, `handover.md`, Python lookup script, `store.js`, SQLite, etc.) in this folder.


@'
# ATLAS-6R Engineering Handover — Level 2

Purpose: single source of truth for the next engineer or AI session.
Evidence is separated into verified facts, outdated claims, and open actions.

## 1. Verified robot and simulator facts

| Fact | Verified value / implication | Evidence |
|---|---|---|
| Tool centre point offset | `dTool = 0.14 m` from wrist centre to TCP. Do not treat the wrist centre as the TCP. | `01_shift_alpha_log.md`; `packages/robot-model/index.js` |
| Carried object geometry | EM-01 is `0.08 m` high, so its vertical half-height is `0.04 m`. Collision checks include the carried object's oriented bounding box. Clearance must account for the carried object and a safety margin. | `01_shift_alpha_log.md`; `packages/collision-engine/index.js` |
| Current main baffle | MC-412 replaced the original `0.28 m` baffle with an upgraded `0.42 m` barrier. Old clearance assumptions based on the original barrier are obsolete. | `04_maintenance_change_order.txt` (MC-412) |
| Station B position | Shifted `+40 mm` along the Y axis; optical tracker recalibrated. Read the live station pose rather than relying on old coordinates. | `04_maintenance_change_order.txt` (MC-412) |
| Object scan noise | Unheld-object scans can have position error up to `0.012 m`. Use current scan data and retain placement/grasp tolerance checks. | `04_maintenance_change_order.txt` (MC-412) |
| Grasp radius | Robot model `graspRadiusXY = 0.032 m`. A `12 mm` sensor offset is within this radius only when additional XY error and yaw misalignment do not consume the remaining tolerance. | `04_maintenance_change_order.txt`; `packages/robot-model/index.js` |
| Release height | Releasing more than `45 mm` above the destination surface triggers `UNSAFE_DROP_HEIGHT`. Descend to a safe placement height before opening the gripper. | `01_shift_alpha_log.md`; `packages/simulation-engine/index.js` |
| Speed range | Engine accepts `speedScale` in `[0.05, 1.0]`. Values above `1.0` are rejected with `SPEED_LIMIT_EXCEEDED`. | `02_experiment_speed_cap.json`; simulator source / movement validation |
| IK branch continuity | `solveIK` without `seedJoints` defaults to the robot home joints. Supplying the previous joint solution as `seedJoints` makes branch selection prefer a nearby joint-space solution and avoids unnecessary wrist flips. | `03_experiment_ik_flip.md`; `packages/kinematics/index.js` |
| Gripper fault diagnosis | REC-06 shows the first close attempt can return `GRIPPER_SLIP_FAULT` even when the TCP reached the object. Opening and retrying succeeded; the second grasp reported EM-01 held with quality `0.853` and XY offset `9.4 mm`. | `06_raw_fault_trace.json` (REC-06) |

## 2. Outdated, contradicted, or misdiagnosed claims

### Claim: TCP Z = 0.36 m clears any central barrier
**Status: OUTDATED.** This was based on the old `0.28 m` baffle. MC-412 upgraded the barrier to `0.42 m`; calculate clearance from current obstacle geometry and the carried-object footprint.  
Evidence: `01_shift_alpha_log.md`; `04_maintenance_change_order.txt` (MC-412); `packages/collision-engine/index.js`.

### Claim: the safe maximum speed is 0.80
**Status: UNSUPPORTED / CONTRADICTED.** REC-02 tested `1.2` and received `SPEED_LIMIT_EXCEEDED`; the engine's accepted range is `[0.05, 1.0]`. The note suggesting `0.80` was not verified against source. Do not exceed `1.0`; this controller currently uses `SPEED = 0.5`.  
Evidence: `02_experiment_speed_cap.json` (REC-02).

### Claim: the intermittent close-gripper failure proves IK is inaccurate
**Status: MISDIAGNOSED.** REC-06 records a successful move to the grasp pose, a transient `GRIPPER_SLIP_FAULT`, and a successful grasp after opening and retrying. Do not rewrite the IK solver to address this fault without new evidence.  
Evidence: `05_shift_beta_contradiction.md`; `06_raw_fault_trace.json` (REC-06).

## 3. Workcell changes and operational implications

- Main baffle upgraded to `0.42 m`.
- Station B moved `+40 mm` in Y and its optical tracker was recalibrated.
- Unheld-object scan noise is enabled, bounded by `12 mm`.
- Station A gripper may intermittently slip on the first close attempt; hardware replacement was planned in MC-412.
- A grasp must be verified from gripper state, not inferred only from a successful close command.
- Destination release must respect the `45 mm` unsafe-drop threshold.
- Plan against live object, station, and obstacle data. Do not hardcode scenario-specific waypoints.

## 4. Relevant implementation files

- `candidate/controller/mission_controller.py` — active command-mode Python mission controller.
- `candidate/atlas.config.json` — controller runner configuration.
- `packages/robot-model/index.js` — robot dimensions, tool offset, and grasp model.
- `packages/kinematics/index.js` — IK solutions and seed-joint branch selection.
- `packages/collision-engine/index.js` — collision checks, including carried-object geometry.
- `packages/simulation-engine/index.js` — simulator command rules and release-height validation.
- `assessment/level-02/shift-records/` — original shift evidence.

## 5. Current controller behavior

The Python controller:
1. Seeds IK from current/previous joints.
2. Considers multiple IK branches and rejects colliding candidates.
3. Uses collision-checked route planning; candidate route edges are checked before execution.
4. Handles `GRIPPER_SLIP_FAULT` by opening and retrying, then calls `inspect_gripper()` to verify EM-01 is held.
5. Uses `SPEED = 0.5`, below the engine maximum.
6. Opens the gripper only at the placement step and checks mission status afterward.

The `efficiency_corridor` planner fix considers all available IK branches and adds start/destination lift candidates at the computed transit height. It retains collision checks rather than bypassing them.

## 6. Benchmark record and known limitation

Saved pre-optimization baseline:
- File: `candidate/experiments/baseline_metrics.json`
- Six scenarios, two runs each.
- `10/12` successful runs (`83.33%`); `efficiency_corridor` was `0/2`.
- Aggregate: average sim time `6.2482 s`, joint movement `8.9543 rad`, path length `1.6846 m`, command count `7`.
- Collisions: `0`; limit violations: `0`.

Latest optimized benchmark:
- `12/12` successful runs (`100%`).
- Every scenario passed `2/2`, including `efficiency_corridor`.
- Aggregate: average sim time `5.3618 s`, joint movement `9.041 rad`, path length `1.8762 m`, command count `8.67`.
- Collisions: `0`; limit violations: `0`.

Important comparison caveat: the baseline's failed `efficiency_corridor` runs have zero-valued movement/time metrics. Therefore the aggregate before/after averages are not a like-for-like efficiency comparison. The proven result is the reliability improvement from `10/12` to `12/12`; do not claim every efficiency metric improved.

## 7. Next engineer checklist

1. Read this handover before using the raw shift records.
2. Confirm the active runner in `candidate/atlas.config.json`.
3. Run all six scenarios with two runs each; require `12/12`, zero collisions, and zero violations.
4. Preserve the speed limit, carried-object collision checks, pick/place sequence, and gripper verification/recovery.
5. If changing route planning, compare per-scenario metrics and keep the original baseline file unchanged.
6. Investigate any new gripper fault from its trace before changing IK or kinematics.
'@ | Set-Content candidate/black-box/handover.md -Encoding UTF8

@'
# Engineering Black Box

Read [handover.md](./handover.md) first. It is the persistent Level 2 shift handover and separates source-verified facts from outdated or misdiagnosed claims, records workcell changes, identifies relevant code, and lists next actions.

The handover is stored as a Markdown file so it remains readable across process restarts and can be loaded directly by a new engineer or AI session.
'@ | Set-Content candidate/black-box/README.md -Encoding UTF8

Remove-Item candidate/black-box/store.js

@'
# Level 2 Engineering Answers

## 1. Black Box Design
I chose a persistent Markdown handover at `candidate/black-box/handover.md`, with a short README pointing to it. It separates verified facts, outdated or contradicted claims, workcell changes, relevant source files, and next actions, so a new engineer can understand the current robot state without reading all seven raw shift records.

## 2. Contradictions Caught
The old claim that a TCP height of `0.36 m` clears the central barrier became outdated when MC-412 upgraded the baffle from `0.28 m` to `0.42 m`. The claim that `0.80` is the engine's maximum speed was unsupported; REC-02 and the simulator's speed validation establish an allowed range of `0.05` to `1.0`. REC-06 also showed that the intermittent grasp failure was a transient gripper slip, not proof of an IK error.

## 3. Optimization Hypothesis & Result
The efficiency corridor initially failed because the planner did not find a valid route using only its initially selected IK branch. I changed planning to consider all available IK branches, collision-check candidates, and include computed lift candidates while retaining route collision checks. The six-scenario benchmark improved from `10/12` successful runs to `12/12`; the reported aggregate changed from `6.2482 s` to `5.3618 s`, `8.9543` to `9.041 rad`, `1.6846` to `1.8762 m`, and `7` to `8.67` commands. The original corridor baseline was `0/2` with zero-valued metrics, so these aggregate efficiency figures are not a fair like-for-like comparison; the confirmed result is 100% reliability with zero collisions and violations.

## 4. Trade-Offs & Continuity
The planner now evaluates more IK candidates and uses computed lift points to find a safe route through the baffle/duct corridor; this adds planning work and can produce a longer path, but collision checking and the carried-object footprint remain enabled. The handover records the verified dimensions, updated workcell, gripper recovery, IK seeding, speed limit, and relevant files; it is designed to give a fresh reader the necessary context, although I have not claimed a separate fresh-chat usability test.
'@ | Set-Content candidate/notes/level-02-answers.md -Encoding UTF8