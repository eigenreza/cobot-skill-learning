import {readFileSync,readdirSync} from "node:fs";
import {resolve} from "node:path";
import {describe,it,expect,beforeAll} from "vitest";
import loadMujoco,{type MainModule} from "@mujoco/mujoco";
import {Physics} from "../physics";
import fixture from "./physics-fixture.json";
let mj:MainModule;
beforeAll(async()=>{
  mj=await loadMujoco({wasmBinary:readFileSync(resolve("node_modules/@mujoco/mujoco/mujoco.wasm"))});
  mj.FS.mkdirTree("/assets/robot",0o777);
  for(const name of readdirSync("../assets/robot")) {
    if(name.endsWith(".stl")||name.endsWith(".obj"))mj.FS.writeFile(`/assets/robot/${name}`,readFileSync(`../assets/robot/${name}`));
  }
  for(const task of ["push","insert"])mj.FS.writeFile(`/assets/${task}.xml`,readFileSync(`../assets/${task}.xml`));
});
describe("native and browser control parity",()=>{
  for(const item of fixture)it(item.task,()=>{
    const physics=new Physics(mj,item.task as "push"|"insert");
    physics.resets=[item.start];physics.reset();
    for(const row of item.sequence){
      if(row.action)physics.step(row.action);
      const actual=physics.observation();
      expect(actual.length).toBe(row.observation.length);
      expect(Math.max(...actual.map((x,i)=>Math.abs(x-row.observation[i])))).toBeLessThan(0.00003);
    }
    physics.dispose();
  });
});
