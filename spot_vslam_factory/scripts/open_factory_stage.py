"""Open the generated factory USD in Isaac Sim and keep simulation alive."""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Open factory stage for Spot VSLAM demo")
parser.add_argument(
    "--usd",
    type=str,
    default="/workspace/isaaclab/my_work/spot_vslam_factory/maps/factory_pipes.usda",
    help="Path to factory USD",
)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import omni.usd


def main():
    ctx = omni.usd.get_context()
    ok = ctx.open_stage(args_cli.usd)
    if not ok:
        print(f"[ERROR] Failed to open stage: {args_cli.usd}")
        return

    print(f"[OK] Stage opened: {args_cli.usd}")
    while simulation_app.is_running():
        simulation_app.update()


if __name__ == "__main__":
    main()
    simulation_app.close()
