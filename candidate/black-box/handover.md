# PROJECT ATLAS — Persistent Black Box Handover

## 1. Purpose
This document preserves verified robot facts, maintenance changes, fault investigations, and controller decisions for the next engineer or AI assistant. Claims are separated into verified facts and outdated or contradicted claims.

## 2. VERIFIED FACTS

### Robot geometry and collision limits
- The tool offset from wrist centre to TCP is 0.14 m. Source: `packages/robot-model/index.js`; corroborated by `assessment/level-02/shift-records/01_shift_alpha_log.md`.
- Energy Module EM-01 is 0.08 m tall. Its half-height is 0.04 m. Collision checking includes the carried module's oriented bounding box (OBB), not just the gripper. Source: `packages/collision-engine/index.js`; `01_shift_alpha_log.md`.
- Release more than 45 mm above the destination surface can trigger `UNSAFE_DROP_HEIGHT`. The controller must descend before opening the gripper. Source: `packages/simulation-engine/index.js`; `01_shift_alpha_log.md`.
- The robot speedScale range is 0.05 to 1.0. REC-02 tested 1.2 and received `SPEED_LIMIT_EXCEEDED`. Source: `02_experiment_speed_cap.json` (REC-02).

### Kinematics
- `solveIK` without `seedJoints` defaults to the robot model's home joints.
- Supplying the previous waypoint's joints as `seedJoints` helps select a nearby IK branch and avoid wrist/shoulder flips.
- IK branches are sorted using joint-space distance from the supplied seed. Source: `packages/kinematics/index.js`; `03_experiment_ik_flip.md` (REC-03).

### Maintenance and workcell changes
- MC-412 replaced `baffle_main` with an upgraded barrier 0.42 m tall. The old 0.28 m barrier height and clearance assumptions are obsolete.
- Station B moved +40 mm along the Y axis and its optical tracker was recalibrated.
- Sensor noise is enabled for unheld-object scans, with maximum position error of 0.012 m.
- Robot model `graspRadiusXY` is 0.032 m. A 12 mm sensor offset is within this radius only when additional XY error and yaw misalignment do not push the object outside the grasp envelope.
- Station A's pneumatic gripper can intermittently produce a first-attempt `GRIPPER_SLIP_FAULT`. A hardware swap was planned. Source: `04_maintenance_change_order.txt` (MC-412).

### Fault investigation
- REC-06 recorded a successful moveToPose followed by a first closeGripper attempt returning `GRIPPER_SLIP_FAULT`.
- Opening the gripper and retrying closeGripper succeeded. The grasp quality was 0.853 and measured XY offset was 9.4 mm, within the 32 mm grasp radius.
- This evidence identifies a transient gripper slip, not an IK positioning failure. Source: `06_raw_fault_trace.json` (REC-06).
- The current Python controller uses seeded IK, checks gripper state, and retries after a slip by opening and closing again. It verifies that EM-01 is held before continuing. Implementation: `candidate/controller/mission_controller.py`.

## 3. OUTDATED, FALSE, OR CONTRADICTED CLAIMS

### Claim A: A TCP height of 0.36 m clears any central barrier
Status: OUTDATED / FALSE after maintenance.
Reason: MC-412 replaced the original 0.28 m baffle with a 0.42 m barrier. The old clearance claim cannot be used for the upgraded workcell. Recalculate clearance using the current obstacle geometry and carried-object footprint.
Evidence: `01_shift_alpha_log.md` and `04_maintenance_change_order.txt` (MC-412).

### Claim B: The maximum allowed speedScale is 0.80
Status: UNSUPPORTED / CONTRADICTED.
Reason: REC-02 tested 1.2 and received SPEED_LIMIT_EXCEEDED. The engine's supported range is 0.05–1.0. The 0.80 figure was an unverified engineer assumption, not the engine limit.
Evidence: `02_experiment_speed_cap.json` (REC-02).

### Claim C: The Station A closeGripper failure proves the IK solver is inaccurate
Status: CONTRADICTED BY FAULT TRACE.
Reason: REC-06 shows moveToPose succeeded, the first close attempt slipped, and a retry after opening the gripper succeeded with a grasp inside the allowed radius. Rewriting the IK solver is not justified by this trace.
Evidence: `05_shift_beta_contradiction.md` and `06_raw_fault_trace.json` (REC-06).

## 4. CURRENT CONTROLLER AND RELEVANT FILES
- Active runner configuration: `candidate/atlas.config.json` (command mode runs `python candidate/controller/mission_controller.py`).
- Main active controller: `candidate/controller/mission_controller.py`.
- Robot geometry: `packages/robot-model/index.js`.
- IK implementation: `packages/kinematics/index.js`.
- Collision checking: `packages/collision-engine/index.js`.
- Drop-height enforcement: `packages/simulation-engine/index.js`.
- Maintenance changes: `assessment/level-02/shift-records/04_maintenance_change_order.txt` (MC-412).
- Slip evidence: `assessment/level-02/shift-records/06_raw_fault_trace.json` (REC-06).

## 5. BENCHMARK AND OPTIMIZATION HANDOVER
The six Level 2 scenarios have passed the latest local validation:
- baseline
- obstacle_barrier
- obstacle_pillar_shifted
- obstacle_inner_block
- efficiency_corridor
- soak_test_fault

The original benchmark baseline is preserved at `candidate/experiments/baseline_metrics.json`. Do not overwrite it with optimized results. The latest benchmark comparison showed 100% pass rate (12/12 runs), zero reported collisions, and zero placement error in the six-scenario validation output. Treat timing comparisons carefully: use the exact output from the latest run, and do not claim an improvement unless the measured value supports it.

## 6. NEXT ENGINEER CHECKLIST
1. Read MC-412 before changing obstacle heights, station positions, or scan assumptions.
2. Preserve collision checking for both the robot and carried object.
3. Keep speedScale within 0.05–1.0.
4. Pass previous joint positions as seedJoints when solving sequential IK waypoints.
5. On GRIPPER_SLIP_FAULT, inspect gripper state and use a controlled open-close retry; verify the object is held before transit.
6. Descend to a safe release height before opening the gripper.
7. Re-run all six Level 2 benchmark scenarios after controller changes.
8. Preserve `candidate/experiments/baseline_metrics.json` as the original comparison baseline.

## 7. SOURCE INDEX
- `assessment/level-02/shift-records/01_shift_alpha_log.md` — tool offset, object dimensions, carried-object collision, old clearance claim, unsafe drop height.
- `assessment/level-02/shift-records/02_experiment_speed_cap.json` — REC-02 speed limit experiment.
- `assessment/level-02/shift-records/03_experiment_ik_flip.md` — REC-03 seeded IK experiment.
- `assessment/level-02/shift-records/04_maintenance_change_order.txt` — MC-412 maintenance changes.
- `assessment/level-02/shift-records/05_shift_beta_contradiction.md` — claims contradicted by fault evidence.
- `assessment/level-02/shift-records/06_raw_fault_trace.json` — REC-06 gripper slip trace.
- `assessment/level-02/shift-records/07_open_questions.md` — REC-07 remaining verification questions.
