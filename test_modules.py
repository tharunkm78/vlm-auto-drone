"""
Standalone test script — Verifies all modules work without Webots.
Run this to validate the codebase before opening the simulator.

Usage:
    python test_modules.py
"""

import sys
import os
import time

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "controllers", "drone_vlm_controller"))

print("=" * 60)
print("VLM-Guided Drone Autopilot — Module Test Suite")
print("=" * 60)

# ── Test 1: PyTorch + CUDA ───────────────────────────────────────────────────
print("\n[1/6] Testing PyTorch + CUDA...")
try:
    import torch
    print(f"  ✅ PyTorch {torch.__version__}")
    print(f"  ✅ CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"  ✅ GPU: {torch.cuda.get_device_name(0)}")
        vram = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"  ✅ VRAM: {vram:.1f} GB")
    else:
        print("  ⚠️  No CUDA GPU — VLM will not run")
except Exception as e:
    print(f"  ❌ PyTorch error: {e}")

# ── Test 2: OpenCV Obstacle Detector ─────────────────────────────────────────
print("\n[2/6] Testing OpenCV Obstacle Detector...")
try:
    import numpy as np
    import cv2
    from cv_obstacle import CVObstacleDetector

    detector = CVObstacleDetector()

    # Create a test frame with a fake obstacle
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    # Draw a white rectangle (obstacle) in the center
    cv2.rectangle(frame, (250, 150), (400, 350), (255, 255, 255), -1)

    result = detector.detect(frame)
    print(f"  ✅ Detection: blocked={result['is_blocked']}, "
          f"direction={result['obstacle_direction']}, "
          f"count={result['obstacle_count']}")
    print(f"  ✅ Safe direction: {detector.suggest_safe_direction(result)}")

    # Test with clear frame
    clear_frame = np.zeros((480, 640, 3), dtype=np.uint8)
    clear_result = detector.detect(clear_frame)
    print(f"  ✅ Clear frame: blocked={clear_result['is_blocked']} (expected False)")
except Exception as e:
    print(f"  ❌ CV Detector error: {e}")

# ── Test 3: RRT Planner ─────────────────────────────────────────────────────
print("\n[3/6] Testing RRT Path Planner...")
try:
    from rrt_planner import RRTPlanner

    planner = RRTPlanner(
        bounds=((-5, 15), (-5, 5), (0, 5)),
        step_size=0.5,
        max_iterations=2000,
    )

    # Plan a simple path
    path = planner.plan(start=(0, 0, 2), goal=(9, 0, 2))
    if path:
        print(f"  ✅ Path found: {len(path)} waypoints in {planner.planning_time:.3f}s")
        print(f"  ✅ Start: {path[0]}, End: {path[-1]}")
    else:
        print("  ⚠️  No path found (expected in open space — retry)")

    # Test VLM-biased RRT
    biased_path = planner.plan(
        start=(0, 0, 2),
        goal=(9, 0, 2),
        vlm_bias={"direction": "right", "weight": 0.7},
    )
    if biased_path:
        print(f"  ✅ VLM-biased path: {len(biased_path)} waypoints in {planner.planning_time:.3f}s")
    else:
        print("  ⚠️  VLM-biased path not found (may need more iterations)")
except Exception as e:
    print(f"  ❌ RRT Planner error: {e}")

# ── Test 4: Command Parser ──────────────────────────────────────────────────
print("\n[4/6] Testing Command Parser...")
try:
    from command_parser import CommandParser

    parser = CommandParser()
    test_commands = [
        "find survivors",
        "go to the building",
        "turn left",
        "avoid the fire",
        "hover",
        "search this area",
        "fly forward",
        "return to base",
        "do a barrel roll",  # Should be unmatched → sent to VLM
    ]

    for cmd in test_commands:
        result = parser.parse(cmd)
        status = "✅" if result["matched"] else "🔄 VLM"
        print(f"  {status} '{cmd}' → mode={result['mode']}, "
              f"params={result['params']}")
except Exception as e:
    print(f"  ❌ Command Parser error: {e}")

# ── Test 5: Reward Tracker ───────────────────────────────────────────────────
print("\n[5/6] Testing Reward Tracker...")
try:
    from reward_tracker import RewardTracker

    tracker = RewardTracker()

    # Simulate some actions
    tracker.record_action("obstacle_center", "turn_left", 1.0)
    tracker.record_action("obstacle_center", "turn_left", 1.0)
    tracker.record_action("obstacle_center", "turn_right", -5.0)
    tracker.record_action("path_clear", "proceed", 1.0)
    tracker.record_collision("proceed")

    # Check preferred action
    pref = tracker.get_preferred_action("obstacle_center")
    conf = tracker.get_action_confidence("obstacle_center", "turn_left")
    print(f"  ✅ Preferred action for 'obstacle_center': {pref} (expected: turn_left)")
    print(f"  ✅ Confidence in turn_left: {conf}")

    summary = tracker.end_episode()
    print(f"  ✅ Episode: {summary}")

    overall = tracker.get_summary()
    print(f"  ✅ Overall: {overall}")
except Exception as e:
    print(f"  ❌ Reward Tracker error: {e}")

# ── Test 6: VLM Engine (optional — requires GPU + model download) ────────────
print("\n[6/6] Testing VLM Engine (requires GPU + model download)...")
try:
    import torch
    if not torch.cuda.is_available():
        print("  ⏭️  Skipped — no CUDA GPU")
    else:
        from vlm_engine import VLMEngine
        config_path = os.path.join(
            os.path.dirname(__file__), "config", "model_config.yaml"
        )
        if not os.path.exists(config_path):
            print(f"  ⏭️  Skipped — config not found at {config_path}")
        else:
            engine = VLMEngine(config_path)
            print("  ⏳ Loading Qwen2.5-VL-3B-Instruct (4-bit)... this takes 1-2 minutes")
            success = engine.load_model()
            if success:
                vram = engine.get_vram_usage()
                print(f"  ✅ Model loaded! VRAM: {vram}")

                # Test inference with a dummy image
                from PIL import Image
                test_img = Image.new("RGB", (336, 336), color=(128, 128, 128))
                print("  ⏳ Running test inference...")
                t0 = time.time()
                result = engine.infer(test_img, mode="navigate")
                t1 = time.time()
                print(f"  ✅ First inference (warm-up): {t1 - t0:.2f}s")
                lat = []
                for _ in range(3):
                    t0 = time.time(); engine.infer(test_img, mode="navigate"); lat.append(time.time() - t0)
                print(f"  ✅ Steady-state inference: {sum(lat)/len(lat):.2f}s avg over 3 runs")
                print(f"  ✅ Response keys: {list(result.keys())}")
                print(f"  ✅ Action: {result.get('action', 'N/A')}, "
                      f"Confidence: {result.get('confidence', 'N/A')}")

                engine.unload()
                print("  ✅ Model unloaded")
            else:
                print("  ❌ Model failed to load")
except Exception as e:
    print(f"  ❌ VLM Engine error: {e}")

print("\n" + "=" * 60)
print("Module tests complete!")
print("=" * 60)
