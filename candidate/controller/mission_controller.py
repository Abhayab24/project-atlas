import sys
import math
import heapq
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "sdk" / "python"))

from atlas_client import AtlasClient

SPEED = 1.0
APPROACH_HEIGHT = 0.09
CLEARANCE = 0.055
MOVE_OVERHEAD = 0.15
JOINT_MAX_VEL = (2.2, 2.0, 2.4, 3.2, 3.2, 4.0)


def check_result(result, action):
    if not result.get("ok"):
        raise RuntimeError(
            f"{action} failed: {result.get('code')} - "
            f"{result.get('message')}"
        )
    return result.get("data")


def distance(a, b):
    return math.sqrt(sum((a[i] - b[i]) ** 2 for i in range(3)))


def joint_move_cost(q_a, q_b):
    """Exact moveJoints simulated duration plus tiny joint-sum tie-breaker."""
    max_t = 0.0
    dq_sum = 0.0
    for i in range(6):
        dq = abs(q_b[i] - q_a[i])
        dq_sum += dq
        t = dq / (JOINT_MAX_VEL[i] * SPEED)
        if t > max_t:
            max_t = t
    return MOVE_OVERHEAD + max_t + 1e-4 * dq_sum


def compute_transit_heights(env, start_z, dest_z, carried_half_height):
    """Derive candidate transit heights including mid-corridor gaps under overhead ducts."""
    workspace = env["workspace"]
    z_min = workspace["zMin"] + 0.06
    z_max = workspace["zMax"] - 0.08
    base_z = max(start_z, dest_z)

    levels = [base_z]
    lower_tops = []
    upper_bottoms = []
    has_tall_cylinder = False

    for obs in env["obstacles"]:
        oz = obs["position"][2]
        if obs["type"] == "box":
            sz = obs["size"][2]
            top = oz + sz / 2
            bottom = oz - sz / 2
            if bottom > base_z + 0.16:
                upper_bottoms.append(bottom)
            else:
                lower_tops.append(top)
                levels.append(top + carried_half_height + CLEARANCE)
        elif obs["type"] == "cylinder":
            top = oz + obs["height"] / 2
            if top > base_z + 0.20:
                has_tall_cylinder = True
            else:
                lower_tops.append(top)
                levels.append(top + carried_half_height + CLEARANCE)

    if lower_tops and upper_bottoms:
        low_top = max(lower_tops)
        high_bottom = min(upper_bottoms)
        # Keep TCP below overhead obstacle taking dTool (0.14m) + arm radius into account
        safe_ceiling = high_bottom - 0.22
        safe_floor = low_top + carried_half_height + 0.04
        if safe_ceiling >= safe_floor:
            levels.append(safe_floor)
            levels.append((safe_floor + safe_ceiling) / 2)
        else:
            levels.append(max(base_z, safe_floor))
    elif upper_bottoms:
        levels.append(min(upper_bottoms) - 0.22)

    if not upper_bottoms and not has_tall_cylinder and lower_tops:
        levels.append(max(lower_tops) + carried_half_height + CLEARANCE)

    # Deduplicate within 0.04m and clamp to safe workspace bounds
    filtered = []
    for z in levels:
        if z < z_min or z > z_max:
            continue
        if not any(abs(z - existing) < 0.04 for existing in filtered):
            filtered.append(z)

    return filtered or [max(z_min, min(z_max, base_z))]


def generate_waypoints(env, start_pos, dest_pos, z_levels, carried_size):
    """Generate compact obstacle-aware detour waypoints across candidate Z levels."""
    points = []
    workspace = env["workspace"]
    carried_radius = math.hypot(carried_size[0] / 2, carried_size[1] / 2)
    margin = CLEARANCE + carried_radius

    def add_point(x, y, z):
        if (
            workspace["xMin"] + 0.04 <= x <= workspace["xMax"] - 0.04
            and workspace["yMin"] + 0.04 <= y <= workspace["yMax"] - 0.04
            and workspace["zMin"] + 0.04 <= z <= workspace["zMax"] - 0.04
        ):
            pt = [x, y, z]
            if not any(distance(pt, p) < 0.045 for p in points):
                points.append(pt)

    for z in z_levels:
        add_point(start_pos[0], start_pos[1], z)
        add_point(dest_pos[0], dest_pos[1], z)

        for obs in env["obstacles"]:
            ox, oy, oz = obs["position"]
            if obs["type"] == "cylinder":
                bottom = oz - obs["height"] / 2
                top = oz + obs["height"] / 2
                if z < bottom - 0.08 or z > top + carried_size[2] / 2 + 0.06:
                    continue
                radius = obs["radius"] + margin
                for i in range(12):
                    angle = 2 * math.pi * i / 12
                    add_point(
                        ox + radius * math.cos(angle),
                        oy + radius * math.sin(angle),
                        z,
                    )
            elif obs["type"] == "box":
                sx, sy, sz = obs["size"]
                bottom = oz - sz / 2
                top = oz + sz / 2
                if z < bottom - 0.16 or z > top + carried_size[2] / 2 + 0.05:
                    continue
                obs_yaw = obs.get("yaw", 0.0)
                hx = (abs(math.cos(obs_yaw)) * sx + abs(math.sin(obs_yaw)) * sy) / 2
                hy = (abs(math.sin(obs_yaw)) * sx + abs(math.cos(obs_yaw)) * sy) / 2
                xmin, xmax = ox - hx - margin, ox + hx + margin
                ymin, ymax = oy - hy - margin, oy + hy + margin
                xmid, ymid = (xmin + xmax) / 2, (ymin + ymax) / 2
                for px, py in (
                    (xmin, ymin), (xmid, ymin), (xmax, ymin),
                    (xmin, ymid), (xmax, ymid),
                    (xmin, ymax), (xmid, ymax), (xmax, ymax),
                ):
                    add_point(px, py, z)

    return points


def plan_safe_route(client, env, destination, yaw):
    """Find and execute the minimum-simTime collision-checked route via Lazy Dijkstra."""
    start_position = check_result(
        client.get_end_effector_pose(),
        "Read current end-effector pose",
    )["position"]

    start_joints = check_result(
        client.get_joint_positions(),
        "Read starting joints",
    )

    object_info = next(obj for obj in env["objects"] if obj["id"] == "EM-01")
    carried_size = object_info["size"]
    carried_half_height = carried_size[2] / 2

    nodes = [{"position": start_position, "joints": start_joints}]

    
    def add_ik_node(position, seed_joints):
        """Add collision-free IK branches and report rejected candidates."""

        result = client.solve_ik(
            {"position": position, "yaw": yaw},
            {"seedJoints": seed_joints}
        )

        if not result.get("ok"):
            print(
                "IK REJECTED:",
                [round(v, 3) for v in position],
                result.get("code"),
                result.get("message")
            )
            return []

        solutions = result["data"].get("allSolutions", [])

        if not solutions:
            solutions = [
                {"joints": result["data"]["joints"]}
            ]

        added = []

        for solution in solutions:
            joints = solution["joints"]
            pose_check = client.check_collision(joints)

            if (
                not pose_check.get("ok")
                or pose_check["data"].get("colliding", True)
            ):
                print(
                    "COLLISION REJECTED:",
                    [round(v, 3) for v in position]
                )
                continue

            nodes.append({
                "position": position,
                "joints": joints
            })

            added.append(len(nodes) - 1)

        if added:
            print(
                "IK ACCEPTED:",
                [round(v, 3) for v in position],
                "branches:",
                len(added)
            )

        return added


    goal_indices = set(add_ik_node(destination, start_joints))
    if not goal_indices:
        raise RuntimeError("No collision-free IK solution for destination approach.")

    # Fast path: check direct joint-space moves to goal branches first.
    best_direct = None
    for g in sorted(goal_indices):
        c = joint_move_cost(start_joints, nodes[g]["joints"])
        if best_direct is None or c < best_direct[0]:
            res = client.check_collision({
                "fromJoints": start_joints,
                "toJoints": nodes[g]["joints"],
            })
            if res.get("ok") and not res["data"].get("colliding", True):
                best_direct = (c, g)

    if best_direct is not None:
        check_result(
            client.move_joints(nodes[best_direct[1]]["joints"], {"speedScale": SPEED}),
            "Execute direct route",
        )
        return

    # Generate multi-height waypoints and run Lazy Dijkstra (verifies edges on demand).
    z_levels = compute_transit_heights(
        env, start_position[2], destination[2], carried_half_height
    )
    candidate_points = generate_waypoints(
        env, start_position, destination, z_levels, carried_size
    )

    for pt in candidate_points:
        add_ik_node(pt, start_joints)

    heap = [(0.0, 0, -1)]
    finalized = {}
    edge_cache = {}
    reached_goal = None

    while heap:
        cost, u, parent = heapq.heappop(heap)
        if u in finalized:
            continue

        if parent != -1:
            key = (min(parent, u), max(parent, u))
            is_free = edge_cache.get(key)
            if is_free is None:
                res = client.check_collision({
                    "fromJoints": nodes[parent]["joints"],
                    "toJoints": nodes[u]["joints"],
                })
                is_free = bool(res.get("ok") and not res["data"].get("colliding", True))
                edge_cache[key] = is_free
            if not is_free:
                continue

        finalized[u] = parent
        if u in goal_indices:
            reached_goal = u
            break

        q_u = nodes[u]["joints"]
        for v in range(len(nodes)):
            if v in finalized:
                continue
            step_cost = joint_move_cost(q_u, nodes[v]["joints"])
            heapq.heappush(heap, (cost + step_cost, v, u))

    if reached_goal is None:
        raise RuntimeError(
            "No collision-free route found. The candidate IK poses or "
            "swept movement connections could not form a safe path."
        )

    route = []
    cur = reached_goal
    while cur != -1:
        route.append(cur)
        cur = finalized[cur]
    route.reverse()

    for idx in route[1:]:
        check_result(
            client.move_joints(nodes[idx]["joints"], {"speedScale": SPEED}),
            "Execute planned waypoint",
        )


def move_to_position(client, position, yaw=0.0):
    """Direct collision-checked movement for short approach and lowering steps."""
    current_joints = check_result(
        client.get_joint_positions(),
        "Read current joints",
    )
    ik = check_result(
        client.solve_ik({"position": position, "yaw": yaw}, {"seedJoints": current_joints}),
        "Inverse kinematics",
    )
    solutions = ik.get("allSolutions") or [{"joints": ik["joints"]}]
    solutions.sort(key=lambda s: joint_move_cost(current_joints, s["joints"]))

    chosen = None
    for sol in solutions:
        collision = check_result(
            client.check_collision({"fromJoints": current_joints, "toJoints": sol["joints"]}),
            "Swept collision check",
        )
        if not collision.get("colliding"):
            chosen = sol["joints"]
            break

    if chosen is None:
        raise RuntimeError(f"Unsafe movement to {position}.")

    check_result(
        client.move_joints(chosen, {"speedScale": SPEED}),
        "Robot movement",
    )


def run_mission(client):
    env = check_result(client.scan_environment(), "Environment scan")
    object_info = next(obj for obj in env["objects"] if obj["id"] == "EM-01")
    destination = env["destination"]

    obj = check_result(client.get_object_pose("EM-01"), "Read object pose")
    obj_position = obj["position"]
    obj_yaw = obj.get("yaw", 0.0)

    print("Scenario:", env.get("scenarioId"))

    # 1. Plan and execute obstacle-aware approach above the object.
    approach = [obj_position[0], obj_position[1], obj_position[2] + APPROACH_HEIGHT]
    plan_safe_route(client, env, approach, obj_yaw)

    # 2. Lower to grasp pose.
    move_to_position(client, obj_position, obj_yaw)

    # 3. Grasp with transient GRIPPER_SLIP_FAULT recovery.
    grasped = False
    for _ in range(2):
        result = client.close_gripper()
        if not result.get("ok"):
            if result.get("code") == "GRIPPER_SLIP_FAULT":
                print("Gripper slip detected. Retrying.")
                check_result(client.open_gripper(), "Open gripper")
                continue
            raise RuntimeError(f"Grasp failed: {result.get('code')}")

        grip = check_result(client.inspect_gripper(), "Inspect gripper")
        if grip.get("holdingObjectId") == "EM-01":
            grasped = True
            break
        check_result(client.open_gripper(), "Open gripper")

    if not grasped:
        raise RuntimeError("Could not securely grasp EM-01")

    # 4. Lift clear of source station.
    move_to_position(client, approach, obj_yaw)

    # 5. Plan and execute obstacle-aware transfer to destination approach.
    dest_position = destination["position"]
    dest_yaw = destination.get("yaw", 0.0)
    dest_approach = [
        dest_position[0],
        dest_position[1],
        dest_position[2] + APPROACH_HEIGHT,
    ]
    plan_safe_route(client, env, dest_approach, dest_yaw)

    # 6. Lower onto destination surface.
    place_position = [
        dest_position[0],
        dest_position[1],
        destination["surfaceZ"] + object_info["size"][2] / 2,
    ]
    move_to_position(client, place_position, dest_yaw)

    # 7. Release and verify.
    check_result(client.open_gripper(), "Release object")
    status = check_result(client.get_mission_status(), "Mission verification")
    if not status.get("success"):
        raise RuntimeError(f"Mission criteria not satisfied: {status}")

    print("MISSION COMPLETED SUCCESSFULLY!")


if __name__ == "__main__":
    with AtlasClient() as atlas:
        run_mission(atlas)
