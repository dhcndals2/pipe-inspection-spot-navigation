"""Open factory stage and place Spot for visual scale check."""

import argparse
import os

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Open factory stage and place Spot robot")
parser.add_argument(
    "--usd",
    type=str,
    default="/workspace/isaaclab/my_work/spot_vslam_factory/maps/factory_pipes.usda",
    help="Factory USD path",
)
parser.add_argument("--spot-prim", type=str, default="/World/Spot", help="Prim path to spawn Spot")
parser.add_argument("--z-offset", type=float, default=0.30, help="Extra Z offset from Spawn marker")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import omni.usd
from isaaclab_assets.robots.spot import SPOT_CFG
from pxr import Gf, UsdGeom


def _get_spawn_position(stage) -> Gf.Vec3d:
    spawn_prim = stage.GetPrimAtPath("/World/Spawn")
    if spawn_prim and spawn_prim.IsValid():
        spawn_xf = UsdGeom.Xformable(spawn_prim)
        spawn_world = spawn_xf.ComputeLocalToWorldTransform(0.0)
        base = spawn_world.ExtractTranslation()
        return Gf.Vec3d(base[0], base[1], base[2] + args_cli.z_offset)
    # fallback
    return Gf.Vec3d(-62.0, 0.0, 0.55)


def _set_translate(prim, pos: Gf.Vec3d):
    xformable = UsdGeom.Xformable(prim)
    target_op = None
    for op in xformable.GetOrderedXformOps():
        if op.GetOpType() == UsdGeom.XformOp.TypeTranslate:
            target_op = op
            break
    if target_op is None:
        target_op = xformable.AddTranslateOp()
    target_op.Set(pos)


def main() -> None:
    usd_path = os.path.abspath(args_cli.usd)
    ctx = omni.usd.get_context()
    ok = ctx.open_stage(usd_path)
    if not ok:
        print(f"[ERROR] Failed to open stage: {usd_path}")
        return

    stage = ctx.get_stage()
    world_prim = stage.GetPrimAtPath("/World")
    if not world_prim or not world_prim.IsValid():
        UsdGeom.Xform.Define(stage, "/World")

    spot_prim = UsdGeom.Xform.Define(stage, args_cli.spot_prim).GetPrim()
    spot_prim.GetReferences().ClearReferences()
    spot_prim.GetReferences().AddReference(SPOT_CFG.spawn.usd_path)
    _set_translate(spot_prim, _get_spawn_position(stage))

    print(f"[INFO] Stage opened: {usd_path}")
    print(f"[INFO] Spot referenced from: {SPOT_CFG.spawn.usd_path}")
    print(f"[INFO] Spot prim: {args_cli.spot_prim}")

    while simulation_app.is_running():
        simulation_app.update()


if __name__ == "__main__":
    main()
    simulation_app.close()
