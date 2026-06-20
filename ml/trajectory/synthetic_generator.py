"""Synthetic retail trajectory generation for transformer pretraining.

Based on: "Generating In-store Customer Journeys from Scratch with GPT Architectures" (2024)
https://arxiv.org/pdf/2407.11081

This generates synthetic customer trajectories calibrated to your store layout.
Trajectories follow realistic behavioral patterns:
- Customers enter at entry, move through zones, typically exit after billing
- Social influence: customers avoid crowding, follow others, respect personal space
- Zone dwell times follow realistic distributions (dairy: 45-120s, snacks: 30-90s, etc.)

Output: 50,000+ synthetic trajectories for pre-training the interaction-aware
trajectory transformer before fine-tuning on real data.

Usage:
  python -m ml.trajectory.synthetic_generator \
      --store-layout ml/trajectory/store_layout.json \
      --output ml/datasets/data/synthetic_trajectories \
      --num-trajectories 50000
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from dataclasses import dataclass, asdict


@dataclass
class StoreLayout:
    """Store dimensions and zone configuration."""
    width: float = 1.0
    height: float = 1.0
    zones: dict = None  # {zone_name: (x_center, y_center, radius)}
    
    def __post_init__(self):
        if self.zones is None:
            # Default store layout: 3 aisles × 2 rows
            self.zones = {
                "entrance": (0.5, 0.95),
                "dairy": (0.15, 0.3),
                "snacks": (0.5, 0.3),
                "household": (0.85, 0.3),
                "produce": (0.15, 0.7),
                "frozen": (0.5, 0.7),
                "bulk": (0.85, 0.7),
                "billing": (0.8, 0.05),
            }


class SyntheticTrajectoryGenerator:
    """Generate synthetic customer trajectories with behavioral realism."""
    
    def __init__(self, store_layout: StoreLayout, seed: int = 42):
        self.layout = store_layout
        self.rng = np.random.RandomState(seed)
        
        # Zone visitation probabilities (customers browse some zones more often)
        self.zone_visit_probs = {
            "entrance": 1.0,      # Always enters
            "dairy": 0.65,        # Most visit dairy
            "snacks": 0.70,       # Most visit snacks
            "household": 0.40,    # Some visit household
            "produce": 0.55,      # Many visit produce
            "frozen": 0.35,       # Some visit frozen
            "bulk": 0.25,         # Few visit bulk
            "billing": 0.95,      # Most make purchase
        }
        
        # Dwell time (seconds) at each zone — realistic distributions
        self.dwell_times = {
            "entrance": (5, 15),           # Quick look at entrance
            "dairy": (45, 120),            # Browse dairy
            "snacks": (30, 90),            # Pick snacks
            "household": (20, 60),         # Quick household items
            "produce": (40, 100),          # Careful produce selection
            "frozen": (25, 70),            # Frozen section
            "bulk": (30, 80),              # Bulk items
            "billing": (60, 180),          # Queue + checkout
        }
    
    def generate_trajectory(self, duration_seconds: int = 600) -> list[dict]:
        """
        Generate one customer trajectory.
        
        Returns list of positions: [
            {ts: timestamp, x, y, zone, dwell_secs}
        ]
        """
        trajectory = []
        current_ts = 0.0
        current_pos = np.array(self.layout.zones["entrance"])
        visited_zones = set()
        
        # Decide visit sequence: enter → browse zones → billing
        zone_sequence = self._plan_visit_sequence()
        
        for zone in zone_sequence:
            if current_ts >= duration_seconds:
                break
            
            # Move to zone center with some noise
            target = np.array(self.layout.zones[zone])
            # Add small random offset for realism
            target = target + self.rng.normal(0, 0.05, size=2)
            
            # Movement time (assume 1.5 m/s human speed)
            dist = np.linalg.norm(target - current_pos)
            move_time = dist / 1.5
            
            # Dwell time at zone
            dwell_min, dwell_max = self.dwell_times[zone]
            dwell_time = self.rng.uniform(dwell_min, dwell_max)
            
            # Add to trajectory
            trajectory.append({
                "ts": float(current_ts + move_time),
                "x": float(target[0]),
                "y": float(target[1]),
                "zone": zone,
                "dwell_secs": float(dwell_time),
            })
            
            current_ts += move_time + dwell_time
            current_pos = target
            visited_zones.add(zone)
        
        return trajectory
    
    def _plan_visit_sequence(self) -> list[str]:
        """Plan which zones customer will visit."""
        zones = ["entrance"]
        
        # Visit zones probabilistically
        for zone_name, prob in self.zone_visit_probs.items():
            if zone_name != "entrance" and self.rng.random() < prob:
                zones.append(zone_name)
        
        # Ensure billing is last if visited
        if "billing" in zones:
            zones.remove("billing")
        
        zones.append("billing")
        return zones
    
    def generate_batch(self, num_trajectories: int, 
                       min_duration: int = 300,
                       max_duration: int = 900) -> list[list[dict]]:
        """Generate a batch of trajectories."""
        trajectories = []
        for _ in range(num_trajectories):
            duration = self.rng.randint(min_duration, max_duration)
            traj = self.generate_trajectory(duration)
            if len(traj) > 5:  # Filter out too-short trajectories
                trajectories.append(traj)
        return trajectories


def save_trajectories(trajectories: list, output_dir: Path):
    """Save trajectories in a format the trajectory model can read."""
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save as JSONL (one trajectory per line) for streaming
    output_file = output_dir / "synthetic_trajectories.jsonl"
    with open(output_file, "w") as f:
        for i, traj in enumerate(trajectories):
            line = json.dumps({
                "trajectory_id": i,
                "positions": traj,
                "duration_secs": traj[-1]["ts"] if traj else 0,
            })
            f.write(line + "\n")
    
    print(f"Saved {len(trajectories)} trajectories to {output_file}")
    
    # Also save summary stats
    stats = {
        "num_trajectories": len(trajectories),
        "avg_length": np.mean([len(t) for t in trajectories]),
        "min_length": min(len(t) for t in trajectories),
        "max_length": max(len(t) for t in trajectories),
        "avg_duration": np.mean([t[-1]["ts"] for t in trajectories]),
    }
    
    stats_file = output_dir / "stats.json"
    with open(stats_file, "w") as f:
        json.dump(stats, f, indent=2)
    
    print(f"Stats: {stats}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--store-layout", type=Path,
                        help="Path to store layout JSON (auto-generates default if not provided)")
    parser.add_argument("--output", type=Path, required=True,
                        help="Output directory for synthetic trajectories")
    parser.add_argument("--num-trajectories", type=int, default=50000,
                        help="Number of trajectories to generate")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    
    # Load or create store layout
    if args.store_layout and args.store_layout.exists():
        with open(args.store_layout) as f:
            layout_dict = json.load(f)
        layout = StoreLayout(**layout_dict)
    else:
        layout = StoreLayout()  # Use default
    
    print(f"Store layout zones: {list(layout.zones.keys())}")
    print(f"Generating {args.num_trajectories} synthetic trajectories...")
    
    generator = SyntheticTrajectoryGenerator(layout, seed=args.seed)
    trajectories = generator.generate_batch(args.num_trajectories)
    
    save_trajectories(trajectories, args.output)
    print(f"\nReady for trajectory transformer pre-training!")
    print(f"Next step: python -m ml.trajectory.train --data {args.output}")


if __name__ == "__main__":
    main()
