
import sys
import math
import heapq
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "sdk" / "python"))

from atlas_client import AtlasClient

SPEED = 0.5
APPROACH_HEIGHT = 0.15
CLEARANCE = 0.14


def check_result(result, action):
    if not result.get("ok"):
        raise RuntimeError(
            f"{action} failed: {result.get('code')} - "
            f"{result.get('message')}"
        )
    return result.get("data")


def distance(a, b):
    return math.sqrt(sum((a[i] - b[i]) ** 2 for i in range(3)))



def generate_waypoints(env, z, carried_size):
    """Generate lateral detours around obstacles using live geometry."""
    points = []
    workspace = env["workspace"]
    # Conservative horizontal radius of the carried rectangular module.
    carried_radius = math.hypot(carried_size[0] / 2, carried_size[1] / 2)
    margin = CLEARANCE + carried_radius

    def add_point(x, y):
        if (workspace["xMin"] + 0.04 <= x <= workspace["xMax"] - 0.04
                and workspace["yMin"] + 0.04 <= y <= workspace["yMax"] - 0.04
                and workspace["zMin"] + 0.04 <= z <= workspace["zMax"] - 0.04):
            point = [x, y, z]
            if not any(distance(point, p) < 0.035 for p in points):
                points.append(point)

    for obstacle in env["obstacles"]:
        x, y, _ = obstacle["position"]

        if obstacle["type"] == "cylinder":
            radius = obstacle["radius"] + margin
            # More samples reduce gaps around a round obstacle.
            for i in range(24):
                angle = 2 * math.pi * i / 24
                add_point(
                    x + radius * math.cos(angle),
                    y + radius * math.sin(angle)
                )

        elif obstacle["type"] == "box":
            sx, sy, _ = obstacle["size"]
            yaw = obstacle.get("yaw", 0.0)

            half_x = (
                abs(math.cos(yaw)) * sx / 2
                + abs(math.sin(yaw)) * sy / 2
            )
            half_y = (
                abs(math.sin(yaw)) * sx / 2
                + abs(math.cos(yaw)) * sy / 2
            )

            xmin = x - half_x - margin
            xmax = x + half_x + margin
            ymin = y - half_y - margin
            ymax = y + half_y + margin

            # Sample each side, including intermediate points.
            for t in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
                add_point(xmin + t * (xmax - xmin), ymin)
                add_point(xmin + t * (xmax - xmin), ymax)
                add_point(xmin, ymin + t * (ymax - ymin))
                add_point(xmax, ymin + t * (ymax - ymin))

    return points


def plan_safe_route(client, env, destination, yaw):
    """Find and execute a collision-checked route around scanned obstacles."""
    current_pose = check_result(
        client.get_end_effector_pose(),
        "Read current end-effector pose"
    )
    start_position = current_pose["position"]
    start_joints = check_result(
        client.get_joint_positions(),
        "Read starting joints"
    )

    object_info = next(
        obj for obj in env["objects"] if obj["id"] == "EM-01"
    )
    carried_size = object_info["size"]
    carried_half_height = carried_size[2] / 2

    highest_box_top = env["workspace"]["zMin"]
    has_tall_cylinder = False

    for obstacle in env["obstacles"]:
        obstacle_z = obstacle["position"][2]
        if obstacle["type"] == "box":
            top = obstacle_z + obstacle["size"][2] / 2
            highest_box_top = max(highest_box_top, top)
        elif obstacle["type"] == "cylinder":
            top = obstacle_z + obstacle["height"] / 2
            if top > start_position[2] + 0.15:
                has_tall_cylinder = True

    workspace = env["workspace"]

    # A tall column is routed around laterally; ordinary box obstacles
    # are crossed at a height derived from their scanned top surfaces.
    if has_tall_cylinder:
        transit_z = start_position[2]
    else:
        transit_z = highest_box_top + CLEARANCE + carried_half_height

    # Never make the transfer plane lower than either endpoint approach.
    transit_z = max(transit_z, start_position[2], destination[2])

    if transit_z > workspace["zMax"] - 0.05:
        raise RuntimeError(
            f"No safe transit height inside workspace: {transit_z:.3f}m"
        )

    print("Calculated transit height:", round(transit_z, 3), "m")

    nodes = [{"position": start_position, "joints": start_joints}]

    def add_ik_node(position, seed_joints):
        result = client.solve_ik(
            {"position": position, "yaw": yaw},
            {"seedJoints": seed_joints}
        )
        if not result.get("ok"):
            return None

        joints = result["data"]["joints"]
        pose_check = client.check_collision(joints)
        if (not pose_check.get("ok")
                or pose_check["data"].get("colliding", True)):
            return None

        nodes.append({"position": position, "joints": joints})
        return len(nodes) - 1

    # For box scenarios, first rise above the obstacles. For a tall
    # cylinder scenario, remain at the current height and go around it.
    if abs(transit_z - start_position[2]) > 0.025:
        start_lift = [start_position[0], start_position[1], transit_z]
        start_lift_index = add_ik_node(start_lift, start_joints)
        if start_lift_index is None:
            raise RuntimeError("Could not find a safe pickup-side lift pose.")
        seed_for_candidates = nodes[start_lift_index]["joints"]
    else:
        seed_for_candidates = start_joints

    candidate_points = generate_waypoints(env, transit_z, carried_size)
    print("Generated transit waypoints:", len(candidate_points))

    for point in candidate_points:
        add_ik_node(point, seed_for_candidates)

    # Add a raised destination-side waypoint only when the transit height
    # differs from the requested destination approach height.
    if abs(transit_z - destination[2]) > 0.025:
        goal_lift = [destination[0], destination[1], transit_z]
        goal_lift_index = add_ik_node(goal_lift, seed_for_candidates)
        if goal_lift_index is None:
            raise RuntimeError("Could not find a safe destination-side lift pose.")
        goal_seed = nodes[goal_lift_index]["joints"]
    else:
        goal_seed = seed_for_candidates

    goal_result = client.solve_ik(
        {"position": destination, "yaw": yaw},
        {"seedJoints": goal_seed}
    )
    goal_joints = check_result(goal_result, "Destination approach IK")["joints"]
    goal_pose_check = check_result(
        client.check_collision(goal_joints),
        "Destination pose collision check"
    )
    if goal_pose_check.get("colliding"):
        raise RuntimeError("Destination approach pose is in collision.")

    nodes.append({"position": destination, "joints": goal_joints})
    goal_index = len(nodes) - 1
    print("Valid route nodes:", len(nodes))

    # Test every possible connection with the simulator's swept-path checker.
    graph = [[] for _ in nodes]
    checked_edges = 0
    for i in range(len(nodes)):
        for j in range(i + 1, len(nodes)):
            result = client.check_collision({
                "fromJoints": nodes[i]["joints"],
                "toJoints": nodes[j]["joints"]
            })
            checked_edges += 1
            if not result.get("ok"):
                continue
            if not result["data"].get("colliding", True):
                edge_cost = distance(nodes[i]["position"], nodes[j]["position"])
                graph[i].append((j, edge_cost))
                graph[j].append((i, edge_cost))

    print("Checked movement connections:", checked_edges)

    # Dijkstra finds the shortest path among collision-free edges.
    costs = [float("inf")] * len(nodes)
    previous = [None] * len(nodes)
    costs[0] = 0.0
    queue = [(0.0, 0)]

    while queue:
        current_cost, current = heapq.heappop(queue)
        if current_cost > costs[current]:
            continue
        if current == goal_index:
            break
        for neighbor, edge_cost in graph[current]:
            new_cost = current_cost + edge_cost
            if new_cost < costs[neighbor]:
                costs[neighbor] = new_cost
                previous[neighbor] = current
                heapq.heappush(queue, (new_cost, neighbor))

    if not math.isfinite(costs[goal_index]):
        raise RuntimeError(
            "No collision-free route found. The candidate IK poses or "
            "swept movement connections could not form a safe path."
        )

    route = []
    current = goal_index
    while current is not None:
        route.append(current)
        current = previous[current]
    route.reverse()

    print("Safe route waypoint count:", len(route) - 1)

    for index in route[1:]:
        check_result(
            client.move_joints(
                nodes[index]["joints"],
                {"speedScale": SPEED}
            ),
            "Execute planned waypoint"
        )

    print("Safe route completed.")

def move_to_position(client, position, yaw=0.0):
    """Direct movement for short approach and lowering movements."""
    target = {"position": position, "yaw": yaw}

    ik = check_result(
        client.solve_ik(target),
        "Inverse kinematics"
    )

    target_joints = ik["joints"]

    current_joints = check_result(
        client.get_joint_positions(),
        "Read current joints"
    )

    collision = check_result(
        client.check_collision({
            "fromJoints": current_joints,
            "toJoints": target_joints
        }),
        "Collision check"
    )

    if collision["colliding"]:
        raise RuntimeError(
            f"Unsafe movement. Contacts: {collision.get('contacts')}"
        )

    check_result(
        client.move_joints(
            target_joints,
            {"speedScale": SPEED}
        ),
        "Robot movement"
    )


def run_mission(client):
    env = check_result(
        client.scan_environment(),
        "Environment scan"
    )

    object_info = next(
        obj for obj in env["objects"]
        if obj["id"] == "EM-01"
    )

    destination = env["destination"]

    obj = check_result(
        client.get_object_pose("EM-01"),
        "Read object pose"
    )

    obj_position = obj["position"]
    obj_yaw = obj.get("yaw", 0.0)

    print("Scenario:", env.get("scenarioId"))
    print("Object position:", obj_position)
    print("Destination:", destination["position"])

    # 1. Approach the object.
    approach = [
        obj_position[0],
        obj_position[1],
        obj_position[2] + APPROACH_HEIGHT
    ]

    move_to_position(client, approach, obj_yaw)

    # 2. Lower to object.
    move_to_position(client, obj_position, obj_yaw)

    # 3. Grasp and handle transient slip.
    grasped = False

    for attempt in range(2):
        result = client.close_gripper()

        if not result.get("ok"):
            if result.get("code") == "GRIPPER_SLIP_FAULT":
                print("Gripper slip detected. Retrying.")
                check_result(
                    client.open_gripper(),
                    "Open gripper"
                )
                continue

            raise RuntimeError(
                f"Grasp failed: {result.get('code')}"
            )

        grip = check_result(
            client.inspect_gripper(),
            "Inspect gripper"
        )

        if grip.get("holdingObjectId") == "EM-01":
            grasped = True
            break

        check_result(
            client.open_gripper(),
            "Open gripper"
        )

    if not grasped:
        raise RuntimeError("Could not securely grasp EM-01")

    print("Object successfully grasped.")

    # 4. Lift.
    move_to_position(client, approach, obj_yaw)

    # 5. Plan and execute obstacle-aware transfer.
    dest_position = destination["position"]
    dest_yaw = destination.get("yaw", 0.0)

    dest_approach = [
        dest_position[0],
        dest_position[1],
        dest_position[2] + APPROACH_HEIGHT
    ]

    plan_safe_route(
        client,
        env,
        dest_approach,
        dest_yaw
    )

    # 6. Lower to the destination center.
    place_position = [
        dest_position[0],
        dest_position[1],
        destination["surfaceZ"] + object_info["size"][2] / 2
    ]

    move_to_position(client, place_position, dest_yaw)

    # 7. Release.
    check_result(
        client.open_gripper(),
        "Release object"
    )

    # 8. Verify.
    status = check_result(
        client.get_mission_status(),
        "Mission verification"
    )

    print("Mission status:", status)

    if not status.get("success"):
        raise RuntimeError(
            f"Mission criteria not satisfied: {status}"
        )

    print("MISSION COMPLETED SUCCESSFULLY!")


if __name__ == "__main__":
    with AtlasClient() as atlas:
        run_mission(atlas)
