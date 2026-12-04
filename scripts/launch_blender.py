"""Run with Blender --python. Loads source without installing into user preferences."""
import json
import sys
import traceback
from pathlib import Path
import bpy

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "blender_addon"), str(ROOT / "scripts")]
import airclay_blender
from airclay.config import config
airclay_blender.register()
control = Path(sys.argv[sys.argv.index("--demo-control") + 1]) if "--demo-control" in sys.argv else None
request = json.loads((control / "request.json").read_text()) if control else {}


def setup():
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.type == "VIEW_3D":
                region = next(r for r in area.regions if r.type == "WINDOW")
                with bpy.context.temp_override(window=window,area=area,region=region):
                    bpy.ops.airclay.create()
                    cfg=config()
                    cfg.update(request.get("settings", {}))
                    bpy.context.scene.airclay.dominant=cfg["dominant"]
                    bpy.context.scene.airclay.orbit_direction=cfg.get("orbit_direction", "surface")
                    bpy.context.scene.airclay.radius=cfg["radius"]
                    bpy.context.scene.airclay.port=0 if control else cfg["port"]
                    area.spaces.active.show_region_ui = True
                    # Remove the factory cube/camera/light only in this fresh startup scene.
                    for obj in list(bpy.context.scene.objects):
                        if obj != bpy.context.scene.airclay.target:
                            bpy.data.objects.remove(obj,do_unlink=True)
                    if request.get("mode") != "replay":
                        if "RUNNING_MODAL" not in bpy.ops.airclay.start():
                            raise RuntimeError("Cannot start the clay receiver")
                    if control:
                        from demo_blender import DemoScene
                        demo = DemoScene(control, request, area, bpy.context.scene.airclay.target)
                        bpy.app.timers.register(demo.tick)
                return None
    return .5

def start():
    try:
        return setup()
    except Exception:
        if control:
            from demo_blender import reply
            reply(control, "error.json", traceback.format_exc())
        raise


bpy.app.timers.register(start, first_interval=1.)
