"""Write deterministic cross-runtime control fixtures."""

import json
from pathlib import Path
import mujoco

from .env import ManipulationEnv


def write_fixtures(output=Path("web/src/test/physics-fixture.json")):
    cases=[]
    for task in ("push","insert"):
        env=ManipulationEnv(task)
        env.reset(7)
        mujoco.mj_forward(env.model,env.data)
        start={"qpos":env.data.qpos.tolist(),"qvel":env.data.qvel.tolist(),
               "ctrl":env.data.ctrl.tolist(),"mocap":env.data.mocap_pos.ravel().tolist(),
               "goal":env.goal.tolist()}
        sequence=[{"observation":env.observe().tolist()}]
        for action in ([0.2,-0.1,0.1],[0.1,0.3,-0.2],[-0.1,0.1,0.05]):
            observation,_,_,_=env.step(action)
            sequence.append({"action":action,"observation":observation.tolist(),
                             "qpos":env.data.qpos.tolist()})
        cases.append({"task":task,"start":start,"sequence":sequence})
        env.close()
    output=Path(output)
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(cases,indent=2)+"\n")
