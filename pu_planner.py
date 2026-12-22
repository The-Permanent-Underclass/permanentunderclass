"""Source checkout entry point: python3 -m pu_planner (no installation needed)."""

from python.pu_planner import Infeasible, Model, load_fleet, load_model, plan

__all__ = ["Infeasible", "Model", "load_fleet", "load_model", "plan"]

if __name__ == "__main__":
    from python.pu_planner.__main__ import main

    raise SystemExit(main())
