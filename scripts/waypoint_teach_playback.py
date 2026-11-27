import os
import sys
import time
import threading
import queue
import argparse
import numpy as np
from pathlib import Path

# reBotArm SDK imports
from reBotArm_control_py.actuator import RebotArm
from reBotArm_control_py.controllers import RebotArmEndPose
import pinocchio as pin
from reBotArm_control_py.kinematics import load_robot_model, get_end_effector_frame_id
from reBotArm_control_py.kinematics.robot_model import pad_q_for_model
from reBotArm_control_py.dynamics import compute_generalized_gravity

# Project-specific imports
root = Path(__file__).resolve().parent.parent
sys.path.append(str(root))
from utils.camera_utils import load_config
from utils.transforms import rotation_matrix_to_euler_zyx
from drivers.robot import GraspDriver, SmoothGravityCompController
from drivers.robot.grasp_driver import ensure_arm_bus_lock, resolve_dm_serial_channel

# ==========================================
# Input Thread helper
# ==========================================
def make_input_thread(line_queue: queue.Queue) -> threading.Thread:
    def _loop():
        while True:
            try:
                line_queue.put(input())
            except EOFError:
                line_queue.put(None)
                break
            except KeyboardInterrupt:
                line_queue.put(None)
                break
    t = threading.Thread(target=_loop, daemon=True)
    t.start()
    return t

# ==========================================
# Main script logic
# ==========================================
def main():
    cfg = load_config(root / "config" / "default.yaml")
    robot_cfg = cfg.get("robot", {})
    
    print("\n=== Waypoint Teach & Playback ===")
    print("Connecting to robot...")
    rebotarm = RebotArm()
    resolve_dm_serial_channel(rebotarm)
    rebotarm.connect()
    ensure_arm_bus_lock(rebotarm)
    
    # Initialize components but don't start the standard controller yet
    controller = RebotArmEndPose(rebotarm, arm_control_mode="mit", use_gravity_ff=True)
    grasp_driver = GraspDriver(
        rebotarm,
        controller,
        gripper_config=robot_cfg.get("gripper"),
        repo_root=robot_cfg.get("repo_root"),
    )
    gc_ctrl = SmoothGravityCompController(
        rebotarm,
        config=robot_cfg.get("gravity_compensation"),
        own_connection=False,
        control_gripper=True,
    )
    
    waypoints = []
    
    line_queue = queue.Queue()
    make_input_thread(line_queue)

    def print_menu():
        print("\n--- Menu ---")
        print("[Enter] Save current TCP pose as waypoint")
        print("[p]     Playback saved waypoints")
        print("[c]     Clear saved waypoints")
        print("[q]     Quit")
        print("-------------")

    print_menu()
    
    # Start in teach mode
    gc_ctrl.start()
    
    # Save the initial home pose before the user moves it
    time.sleep(0.5)
    initial_home_pose = grasp_driver.get_tcp_pose()
    hx, hy, hz = initial_home_pose[:3, 3]
    hroll, hpitch, hyaw = rotation_matrix_to_euler_zyx(initial_home_pose[:3, :3])
    print(f"\n-> Captured Initial Pose as Home: X={hx:.3f} Y={hy:.3f} Z={hz:.3f}")
    
    mode = "TEACH"

    try:
        while True:
            try:
                line = line_queue.get(timeout=0.1)
                if line is None: 
                    break
                
                line = line.strip().lower()
                
                if mode == "TEACH":
                    if line == "":
                        # Save current pose
                        T = grasp_driver.get_tcp_pose()
                        waypoints.append(T)
                        t = T[:3, 3]
                        R = T[:3, :3]
                        r, p, y = rotation_matrix_to_euler_zyx(R)
                        print(f"-> Saved WP #{len(waypoints)}: X={t[0]:.3f} Y={t[1]:.3f} Z={t[2]:.3f} | RPY=({r:.2f}, {p:.2f}, {y:.2f})")
                    
                    elif line == "c":
                        waypoints.clear()
                        print("-> Waypoints cleared.")
                    
                    elif line == "p":
                        if not waypoints:
                            print("-> No waypoints to playback!")
                            continue
                        
                        print("\n=== Starting Playback ===")
                        speed_str = input("Enter playback duration per waypoint in seconds (default 3.0): ")
                        try:
                            duration = float(speed_str) if speed_str.strip() else 3.0
                        except ValueError:
                            print("Invalid input, defaulting to 3.0s")
                            duration = 3.0
                            
                        # Switch to playback mode
                        mode = "PLAYBACK"
                        gc_ctrl.stop()
                        
                        # Wait a bit for the gc loop to stop completely
                        time.sleep(0.5)
                        
                        # Read current state to seed the controller safely
                        q_now = rebotarm.get_state()[0][: rebotarm.arm.num_joints]
                        controller._q_target[:] = q_now
                        controller.start()
                        
                        # Go to home state first
                        print("Moving to Initial Home Pose first...")
                        
                        controller.move_to_traj(hx, hy, hz, roll=hroll, pitch=hpitch, yaw=hyaw, duration=duration)
                        time.sleep(duration + 0.5)
                        
                        print("Moving through waypoints...")
                        for i, wp in enumerate(waypoints):
                            t = wp[:3, 3]
                            r, p, y = rotation_matrix_to_euler_zyx(wp[:3, :3])
                            print(f"  -> Moving to WP #{i+1}...")
                            
                            controller.move_to_traj(t[0], t[1], t[2], roll=r, pitch=p, yaw=y, duration=duration)
                            
                            # Wait for motion to finish
                            time.sleep(duration + 0.5)
                        
                        print("=== Playback Complete ===")
                        # Switch back to teach mode
                        rebotarm.stop_control_loop()
                        time.sleep(0.5)
                        gc_ctrl.start()
                        mode = "TEACH"
                        print("-> Returned to TEACH mode. You can move the arm manually again.")
                        print_menu()
                        
                    elif line == "q":
                        break
                    
            except queue.Empty:
                pass

    except KeyboardInterrupt:
        print("\nInterrupted.")
        
    finally:
        print("\nShutting down safely...")
        if mode == "TEACH":
            gc_ctrl.stop()
        else:
            rebotarm.stop_control_loop()
            
        # Send arm to ready pose before disconnecting
        try:
            print("Moving to Initial Home Pose before shutdown...")
            time.sleep(0.5)
            q_now = rebotarm.get_state()[0][: rebotarm.arm.num_joints]
            controller._q_target[:] = q_now
            controller.start()
            
            controller.move_to_traj(hx, hy, hz, roll=hroll, pitch=hpitch, yaw=hyaw, duration=3.0)
            time.sleep(3.5)
            rebotarm.stop_control_loop()
        except Exception as e:
            print(f"Could not return to home pose: {e}")
            
        try:
            rebotarm.disconnect()
        except Exception:
            pass
        print("Disconnected.")
        os._exit(0)

if __name__ == "__main__":
    main()
